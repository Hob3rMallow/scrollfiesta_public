static int apr_workspace_selftest(void)
{
    AsmRepairOpts opts;AsmRepair_defaults(&opts);opts.compact=1;int failures=0;
    AprWorkspace work={0};opts.workspace=&work;
    size_t ordinary=apr_workspace_estimate(2000,4000,200,8);
    size_t dense=apr_workspace_estimate(160000,320000,2000,22);
    if(!(ordinary<dense) || !apr_workspace_check(&opts,dense) || work.exceeded || work.estimate!=dense)failures++;
    /* Equal face counts can have radically different witness/solver storage. */
    size_t constrained=apr_workspace_estimate(2000,4000,4000000,8);
    if(!(constrained>opts.patch_bytes) || apr_workspace_check(&opts,constrained) || !work.exceeded)failures++;
    work=(AprWorkspace){0};opts.patch_bytes=ordinary-1;
    if(apr_workspace_check(&opts,ordinary) || !work.exceeded)failures++;
    work=(AprWorkspace){0};opts.patch_bytes=ordinary;work.peak=ordinary+1;
    if(apr_workspace_check(&opts,0) || !work.exceeded)failures++;
    if(apr_workspace_estimate(SIZE_MAX,1,1,1)!=SIZE_MAX || apr_workspace_estimate(1,SIZE_MAX,1,1)!=SIZE_MAX)failures++;
    size_t bytes=0;
    if(!apr_process_bytes(&bytes) || !bytes)failures++;
    fprintf(stderr,"  workspace bytes, dense eligible mesh, witness cost, observed growth and overflow: %s\n",failures?"FAIL":"ok");
    return failures;
}

/* (2026-11-02) The deterministic per-correction workspace (apr_thread_bytes): a thread's own arena chunks and counted
 * TAUCS blocks raise and lower its count exactly, a block freed by another thread is taken back from its owner, and a
 * correction's workspace ignores what another thread allocates meanwhile (the process sample counted it). */
extern void *taucs_malloc_stub(size_t size);
extern void *taucs_realloc_stub(void *ptr, size_t size);
extern void  taucs_free_stub(void *ptr);
static int apr_thread_workspace_selftest(void)
{
    int failures=0;const size_t mb=(size_t)1<<20;
    /* the thread's own arena and counted heap */
    long long a0=Arena_thread_live_bytes(),t0=taucs_thread_live_bytes();
    Arena_T arena=Arena_new_sized(mb);void *carve=ARENA_ALLOC(arena,3*mb);(void)carve;
    long long a1=Arena_thread_live_bytes();
    Arena_dispose(&arena);
    long long a2=Arena_thread_live_bytes();
    if(!(a1-a0>=(long long)(3*mb)) || a2!=a0)failures++;
    void *block=taucs_malloc_stub(mb);long long t1=taucs_thread_live_bytes();
    block=taucs_realloc_stub(block,2*mb);long long t2=taucs_thread_live_bytes();
    taucs_free_stub(block);long long t3=taucs_thread_live_bytes();
#if defined(SPARSE_TAUCS_THREAD_SAFE)
    if(t1-t0!=(long long)mb || t2-t0!=(long long)(2*mb) || t3!=t0)failures++;
#else
    (void)t1;(void)t2;(void)t3;
#endif
    /* a block allocated on one thread and freed on another returns to its owner; a workspace on thread 1 measures
     * only thread 1's growth while thread 0 allocates 64 MB beside it */
    void *shared=NULL;long long owner_before=0,owner_after=0;int threads=1;size_t used_beside=SIZE_MAX,used_own=0;
    AsmRepairOpts opts;AsmRepair_defaults(&opts);opts.compact=1;opts.patch_bytes=32*mb;
    AprWorkspace work={0};work.thread_bytes=1;opts.workspace=&work;int exceeded_beside=-1,exceeded_own=-1;
#pragma omp parallel num_threads(2)
    {
        int tid=0;
#ifdef _OPENMP
        tid=omp_get_thread_num();
#pragma omp single
        threads=omp_get_num_threads();
#endif
        if(tid==1){owner_before=taucs_thread_live_bytes();shared=taucs_malloc_stub(mb);work.measured=apr_thread_bytes(&work.entry);}
#pragma omp barrier
        void *beside=NULL;
        if(tid==0){taucs_free_stub(shared);beside=taucs_malloc_stub(64*mb);}
#pragma omp barrier
        if(tid==1){
            owner_after=taucs_thread_live_bytes();
            exceeded_beside=!apr_workspace_check(&opts,0);used_beside=work.peak;
            void *own=taucs_malloc_stub(48*mb);
            exceeded_own=!apr_workspace_check(&opts,0);used_own=work.peak;
            taucs_free_stub(own);
        }
#pragma omp barrier
        if(tid==0)taucs_free_stub(beside);
    }
#if defined(SPARSE_TAUCS_THREAD_SAFE)
    /* thread 1's count fell back by the 1 MB block thread 0 freed: its workspace entry was taken after the block, so
     * the measured growth is negative there and counts as 0 */
    if(threads==2 && (owner_after!=owner_before || exceeded_beside!=0 || used_beside!=0 || exceeded_own!=1 || used_own!=47*mb))failures++;
#else
    (void)owner_before;(void)owner_after;(void)used_beside;(void)used_own;(void)exceeded_beside;(void)exceeded_own;
#endif
    fprintf(stderr,"  deterministic correction workspace (own arena and heap counted, cross-thread free returns to its owner, "
        "another thread's 64 MB ignored, own 48 MB trips a 32 MB budget; %d threads): %s\n",threads,failures?"FAIL":"ok");
    return failures;
}
