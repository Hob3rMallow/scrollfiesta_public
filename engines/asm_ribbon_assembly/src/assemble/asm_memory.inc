/* Memory available to this grow/join process, including enforced Windows job
 * limits. Host free RAM alone can be far larger than an orchestrator claim.
 * This changes admission concurrency, not geometry or the oversized-alone
 * policy. Estimates still are not a guarantee against allocation failure. */
typedef struct AlfMemory {
    double physical, commit, job_limit, job_used, process_limit, process_used;
    int job_peak_fallback, query_failed;
} AlfMemory;

static double alf_mem_headroom(double limit, double used)
{
    return isfinite(limit) && isfinite(used) && limit > used && used >= 0 ? limit-used : 0;
}

static double alf_mem_select(const AlfMemory *m)
{
    double available = isfinite(m->physical) && m->physical > 0 ? m->physical : 0;
    if (m->commit >= 0) available = fmin(available, m->commit);
    if (m->job_limit >= 0) available = fmin(available, alf_mem_headroom(m->job_limit,m->job_used));
    if (m->process_limit >= 0) available = fmin(available, alf_mem_headroom(m->process_limit,m->process_used));
    return m->query_failed ? 0 : available;
}

static AlfMemory alf_mem_query(void)
{
    AlfMemory m; memset(&m,0,sizeof m);
    m.commit = m.job_limit = m.process_limit = -1;
#ifdef _WIN32
    MEMORYSTATUSEX ms; memset(&ms,0,sizeof ms); ms.dwLength = sizeof ms;
    if (GlobalMemoryStatusEx(&ms)) {
        m.physical = (double)ms.ullAvailPhys;
        m.commit = (double)ms.ullAvailPageFile;
    }
    BOOL in_job = FALSE;
    if (!IsProcessInJob(GetCurrentProcess(),NULL,&in_job)) m.query_failed = 1;
    else if (in_job) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits; memset(&limits,0,sizeof limits);
        /* NULL queries the immediate job, which owns this orchestrator task.
         * Its enclosing CPU envelope is separately enforced by the scheduler. */
        if (!QueryInformationJobObject(NULL,JobObjectExtendedLimitInformation,&limits,sizeof limits,NULL)) m.query_failed = 1;
        else {
            DWORD flags = limits.BasicLimitInformation.LimitFlags;
            if (flags & JOB_OBJECT_LIMIT_JOB_MEMORY) {
                /* MemoryUsageInformation (28), also used by Microsoft's hcsshim,
                 * reports current job commit. Older systems can refuse it; the
                 * documented peak is then a conservative upper bound on use. */
                struct { ULONG64 job, peak; } usage = {0,0};
                m.job_limit = (double)limits.JobMemoryLimit;
                if (QueryInformationJobObject(NULL,(JOBOBJECTINFOCLASS)28,&usage,sizeof usage,NULL))
                    m.job_used = (double)usage.job;
                else { m.job_used = (double)limits.PeakJobMemoryUsed; m.job_peak_fallback = 1; }
            }
            if (flags & JOB_OBJECT_LIMIT_PROCESS_MEMORY) {
                PROCESS_MEMORY_COUNTERS_EX pmc; memset(&pmc,0,sizeof pmc); pmc.cb = sizeof pmc;
                m.process_limit = (double)limits.ProcessMemoryLimit;
                m.process_used = GetProcessMemoryInfo(GetCurrentProcess(),(PROCESS_MEMORY_COUNTERS *)&pmc,sizeof pmc)
                    ? (double)pmc.PrivateUsage : (double)limits.PeakProcessMemoryUsed;
            }
        }
    }
#else
    FILE *fp = fopen("/proc/meminfo", "rb"); char line[256];
    if (fp) {
        while (fgets(line,sizeof line,fp)) { unsigned long long kb = 0; if (sscanf(line,"MemAvailable: %llu kB",&kb) == 1) m.physical = 1024.0*(double)kb; }
        fclose(fp);
    }
#endif
    return m;
}

static double alf_mem_available(void)
{
    AlfMemory m = alf_mem_query();
    double available = alf_mem_select(&m);
#ifdef _WIN32
    const double G = 1073741824.0;
    fprintf(stderr,"[piece grow] available memory: physical %.2f GiB, commit %.2f GiB, job remaining %.2f GiB, "
                   "process remaining %.2f GiB; admission %.2f GiB%s%s\n",
            m.physical/G,m.commit/G,
            m.job_limit >= 0 ? alf_mem_headroom(m.job_limit,m.job_used)/G : -1,
            m.process_limit >= 0 ? alf_mem_headroom(m.process_limit,m.process_used)/G : -1,
            available/G,m.job_peak_fallback ? " (conservative job peak fallback)" : "",
            m.query_failed ? " (job query failed; serial admission)" : "");
#endif
    return available;
}

/* (afgw8) the same figure without the Windows report line: the growth admission's measured guard reads it often */
static double alf_mem_available_quiet(void)
{
    AlfMemory m = alf_mem_query();
    return alf_mem_select(&m);
}

static int alf_memory_selftest(void)
{
    AlfMemory m; memset(&m,0,sizeof m);
    m.physical = 256; m.commit = 300; m.job_limit = 8; m.job_used = 2; m.process_limit = -1;
    int failures = alf_mem_select(&m) != 6;
    m.process_limit = 4; m.process_used = 1; failures += alf_mem_select(&m) != 3;
    m.commit = 2; failures += alf_mem_select(&m) != 2;
    m.physical = 1; failures += alf_mem_select(&m) != 1;
    m.job_used = 9; failures += alf_mem_select(&m) != 0;
    m.job_used = 8; failures += alf_mem_select(&m) != 0;
    m.job_limit = m.process_limit = -1; m.commit = 0; failures += alf_mem_select(&m) != 0;
    m.commit = -1; failures += alf_mem_select(&m) != 1;
    m.query_failed = 1; failures += alf_mem_select(&m) != 0;
    m.query_failed = 0; m.physical = NAN; failures += alf_mem_select(&m) != 0;
    failures += alf_mem_headroom(8,-1) != 0 || alf_mem_headroom(8,NAN) != 0;
    fprintf(stderr,"[layer fill selftest] memory admission: host, commit, job and process limits; %d failures\n",failures);
    return failures;
}
