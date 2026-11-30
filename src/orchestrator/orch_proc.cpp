/* Windows job objects; orch_proc_posix.cpp is the POSIX twin */
#ifdef _WIN32

#include "orch_proc.h"
#include "orch_json.h"
#include "orch_store.h"

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#include <shellapi.h>
#include <tlhelp32.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <map>
#include <mutex>

namespace orch {

std::wstring widen(const std::string &s)
{
    if (s.empty()) return std::wstring();
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w((size_t)n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), &w[0], n);
    return w;
}

std::string narrow(const std::wstring &w)
{
    if (w.empty()) return std::string();
    int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string s((size_t)n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), &s[0], n, nullptr, nullptr);
    return s;
}

std::wstring proc_quote(const std::wstring &arg)
{
    if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) return arg;
    std::wstring out = L"\"";
    for (size_t i = 0;; i++) {
        size_t slashes = 0;
        while (i < arg.size() && arg[i] == L'\\') { i++; slashes++; }
        if (i == arg.size()) { out.append(slashes * 2, L'\\'); break; }
        if (arg[i] == L'"') { out.append(slashes * 2 + 1, L'\\'); out += L'"'; }
        else { out.append(slashes, L'\\'); out += arg[i]; }
    }
    out += L'"';
    return out;
}

static HANDLE completion_port()
{
    static HANDLE port = nullptr;
    static std::once_flag once;
    std::call_once(once, []() { port = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 1); });
    return port;
}

static std::wstring self_exe_path()
{
    wchar_t buf[MAX_PATH * 4];
    DWORD n = GetModuleFileNameW(nullptr, buf, (DWORD)(sizeof buf / sizeof buf[0]));
    return std::wstring(buf, n);
}

/* the inherited environment with overrides, as a sorted UNICODE block */
static std::wstring env_block(const std::vector<std::pair<std::string, std::string>> &env)
{
    std::map<std::wstring, std::pair<std::wstring, std::wstring>> vars;   /* upper-cased key -> (key, value) */
    wchar_t *base = GetEnvironmentStringsW();
    for (const wchar_t *p = base; p && *p; p += wcslen(p) + 1) {
        std::wstring kv(p);
        size_t eq = kv.find(L'=', 1);           /* "=C:=C:\..." entries keep their leading '=' */
        if (eq == std::wstring::npos) continue;
        std::wstring key = kv.substr(0, eq), up = key;
        for (auto &c : up) c = (wchar_t)towupper(c);
        vars[up] = {key, kv.substr(eq + 1)};
    }
    if (base) FreeEnvironmentStringsW(base);
    for (const auto &kv : env) {
        std::wstring key = widen(kv.first), up = key;
        for (auto &c : up) c = (wchar_t)towupper(c);
        vars[up] = {key, widen(kv.second)};
    }
    std::wstring block;
    for (const auto &kv : vars) { block += kv.second.first; block += L'='; block += kv.second.second; block += L'\0'; }
    block += L'\0';
    return block;
}

static std::mutex g_envelope_mu;               /* guards g_envelope: a launch runs off the scheduler lock */
static HANDLE g_envelope = nullptr;            /* the CPU envelope (proc_envelope_open) */

static HANDLE envelope_handle()
{
    std::lock_guard<std::mutex> g(g_envelope_mu);
    return g_envelope;
}

int proc_envelope_open(const std::string &name, std::string &err)
{
    std::lock_guard<std::mutex> g(g_envelope_mu);
    if (g_envelope) return 0;
    HANDLE e = CreateJobObjectW(nullptr, widen(name).c_str());     /* ERROR_ALREADY_EXISTS: the live envelope, opened */
    if (!e) {
        err = "cannot create or open the CPU envelope " + name + " (error " + std::to_string(GetLastError()) + ")";
        return -1;
    }
    g_envelope = e;
    return 0;
}

int proc_envelope_set_threads(double threads, int cores, std::string &err)
{
    std::lock_guard<std::mutex> g(g_envelope_mu);
    if (!g_envelope) { err = "the CPU envelope is not open"; return -1; }
    JOBOBJECT_CPU_RATE_CONTROL_INFORMATION r;
    ZeroMemory(&r, sizeof r);
    r.ControlFlags = JOB_OBJECT_CPU_RATE_CONTROL_ENABLE | JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP;
    double rate = cores > 0 ? threads / (double)cores * 10000.0 : 10000.0;
    r.CpuRate = (DWORD)std::max(1.0, std::min(10000.0, std::floor(rate + 0.5)));
    if (!SetInformationJobObject(g_envelope, JobObjectCpuRateControlInformation, &r, sizeof r)) {
        err = "the CPU envelope refused its cap (error " + std::to_string(GetLastError()) + ")";
        return -1;
    }
    return 0;
}

double proc_envelope_threads(int cores)
{
    std::lock_guard<std::mutex> g(g_envelope_mu);
    if (!g_envelope) return -1;
    JOBOBJECT_CPU_RATE_CONTROL_INFORMATION r;
    ZeroMemory(&r, sizeof r);
    if (!QueryInformationJobObject(g_envelope, JobObjectCpuRateControlInformation, &r, sizeof r, nullptr)) return -1;
    if (!(r.ControlFlags & JOB_OBJECT_CPU_RATE_CONTROL_ENABLE)) return -1;
    return (double)r.CpuRate / 10000.0 * (double)cores;
}

bool proc_envelope_is_open()
{
    return envelope_handle() != nullptr;
}

int proc_in_envelope(const ProcHandle &h)
{
    HANDLE envelope = envelope_handle();
    if (!envelope) return 0;
    BOOL in = FALSE;
    if (h.process && IsProcessInJob(h.process, envelope, &in)) return in ? 1 : 0;
    if (!h.job) return -1;
    /* a re-opened job: any of its processes answers for all of them (they share its object's place in the hierarchy) */
    struct { JOBOBJECT_BASIC_PROCESS_ID_LIST list; ULONG_PTR more[63]; } ids;
    ZeroMemory(&ids, sizeof ids);
    if (!QueryInformationJobObject(h.job, JobObjectBasicProcessIdList, &ids, sizeof ids, nullptr) && GetLastError() != ERROR_MORE_DATA)
        return -1;
    for (DWORD k = 0; k < ids.list.NumberOfProcessIdsInList && k < 64; k++) {
        HANDLE p = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, (DWORD)ids.list.ProcessIdList[k]);
        if (!p) continue;
        BOOL ok = IsProcessInJob(p, envelope, &in);
        CloseHandle(p);
        if (ok) return in ? 1 : 0;
    }
    return -1;
}

void proc_envelope_close()
{
    std::lock_guard<std::mutex> g(g_envelope_mu);
    if (g_envelope) CloseHandle(g_envelope);
    g_envelope = nullptr;
}

static int launch_impl(const ProcSpec &spec, ProcHandle &h, std::string &err, bool use_envelope)
{
    h = ProcHandle();
    if (spec.argv.empty()) { err = "empty argv"; return -1; }
    std::wstring child;
    for (size_t i = 0; i < spec.argv.size(); i++) { if (i) child += L' '; child += proc_quote(widen(spec.argv[i])); }
    std::wstring cmd = proc_quote(self_exe_path()) + L" shim " + proc_quote(widen(spec.exit_path)) + L" " + proc_quote(child);
    SECURITY_ATTRIBUTES sa = {sizeof sa, nullptr, TRUE};
    HANDLE log = CreateFileW(widen(spec.log_path).c_str(), FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                             &sa, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (log == INVALID_HANDLE_VALUE) { err = "cannot open log " + spec.log_path; return -1; }
    HANDLE nul = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);
    HANDLE job = CreateJobObjectW(nullptr, widen(spec.job_name).c_str());
    if (!job || GetLastError() == ERROR_ALREADY_EXISTS) {
        err = "job object " + spec.job_name + (job ? " already exists" : " cannot be created");
        if (job) CloseHandle(job);
        CloseHandle(log); if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
        return -1;
    }
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION li;
    ZeroMemory(&li, sizeof li);
    li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PRIORITY_CLASS | (spec.mem_cap ? JOB_OBJECT_LIMIT_JOB_MEMORY : 0);
    li.BasicLimitInformation.PriorityClass = BELOW_NORMAL_PRIORITY_CLASS;
    li.JobMemoryLimit = (SIZE_T)spec.mem_cap;
    JOBOBJECT_ASSOCIATE_COMPLETION_PORT acp;
    acp.CompletionKey = (PVOID)(uintptr_t)spec.completion_key;
    acp.CompletionPort = completion_port();
    if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, &li, sizeof li) ||
        (acp.CompletionPort && !SetInformationJobObject(job, JobObjectAssociateCompletionPortInformation, &acp, sizeof acp))) {
        err = "job object limits refused";
        CloseHandle(job); CloseHandle(log); if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
        return -1;
    }
    SIZE_T attr_size = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &attr_size);
    std::vector<unsigned char> attr_buf(attr_size);
    auto attrs = (LPPROC_THREAD_ATTRIBUTE_LIST)attr_buf.data();
    HANDLE inherit[2] = {log, nul};
    DWORD n_inherit = nul != INVALID_HANDLE_VALUE ? 2 : 1;
    bool attr_ok = InitializeProcThreadAttributeList(attrs, 1, 0, &attr_size) &&
                   UpdateProcThreadAttribute(attrs, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherit, n_inherit * sizeof(HANDLE), nullptr, nullptr);
    STARTUPINFOEXW si;
    ZeroMemory(&si, sizeof si);
    si.StartupInfo.cb = sizeof si;
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdInput = nul != INVALID_HANDLE_VALUE ? nul : nullptr;
    si.StartupInfo.hStdOutput = log;
    si.StartupInfo.hStdError = log;
    si.lpAttributeList = attr_ok ? attrs : nullptr;
    std::wstring env = env_block(spec.env);
    std::wstring cmd_buf = cmd;
    std::wstring cwd = widen(spec.cwd);
    PROCESS_INFORMATION pi;
    ZeroMemory(&pi, sizeof pi);
    DWORD flags = CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT | CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS |
                  (attr_ok ? EXTENDED_STARTUPINFO_PRESENT : 0);
    BOOL ok = CreateProcessW(nullptr, &cmd_buf[0], nullptr, nullptr, TRUE, flags, (LPVOID)env.data(),
                             cwd.empty() ? nullptr : cwd.c_str(), &si.StartupInfo, &pi);
    DWORD create_error = ok ? 0 : GetLastError();
    if (attr_ok) DeleteProcThreadAttributeList(attrs);
    CloseHandle(log);
    if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
    if (!ok) {
        err = "CreateProcess failed (" + std::to_string(create_error) + ")";
        CloseHandle(job);
        return -1;
    }
    /* the CPU envelope first, then the job's own object, which is then nested under it: a process already in a job can
     * join only an empty job or one in its own hierarchy, so the other order fails once the envelope holds anyone */
    HANDLE envelope = use_envelope ? envelope_handle() : nullptr;
    bool enveloped = envelope && AssignProcessToJobObject(envelope, pi.hProcess);
    if (!AssignProcessToJobObject(job, pi.hProcess)) {
        DWORD assign_error = GetLastError();
        TerminateProcess(pi.hProcess, 1);
        CloseHandle(pi.hThread); CloseHandle(pi.hProcess); CloseHandle(job);
        if (enveloped) return launch_impl(spec, h, err, false);    /* never fail a launch for the envelope: outside it */
        err = "AssignProcessToJobObject failed (" + std::to_string(assign_error) + ")";
        return -1;
    }
    /* give the shim its own handle to the job object before it runs. A named kernel object loses its NAME when its
     * last handle closes -- the processes in it keep it alive, unnamed -- so without a handle outside the
     * orchestrator a restarted orchestrator cannot re-open the jobs it launched (2026-10-07: two live jobs read as
     * lost after a restart). Duplicated here, not opened by name in the shim, so an orchestrator that exits right
     * after the launch cannot win the race; not inheritable, so the job's own command never holds it; closed when
     * the shim exits. If this fails, a restart still follows the job through its shim process. */
    HANDLE in_shim = nullptr;
    DuplicateHandle(GetCurrentProcess(), job, pi.hProcess, &in_shim, JOB_OBJECT_QUERY, FALSE, 0);
    /* and one to the envelope: its name then lives as long as any job in it, so a restarted serve opens this envelope
     * instead of making a second one (the 2026-10-07 lesson above, for the parent) */
    HANDLE envelope_in_shim = nullptr;
    if (enveloped) DuplicateHandle(GetCurrentProcess(), envelope, pi.hProcess, &envelope_in_shim, JOB_OBJECT_QUERY, FALSE, 0);
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);
    h.job = job;
    h.process = pi.hProcess;
    h.pid = pi.dwProcessId;
    h.enveloped = enveloped;
    FILETIME c, e, k, u;
    if (GetProcessTimes(pi.hProcess, &c, &e, &k, &u)) h.created = ((uint64_t)c.dwHighDateTime << 32) | c.dwLowDateTime;
    return 0;
}

int proc_launch(const ProcSpec &spec, ProcHandle &h, std::string &err)
{
    return launch_impl(spec, h, err, true);
}

/* JOBOBJECT_MEMORY_USAGE_INFORMATION (information class 28, Windows 10) -- not in every SDK header */
struct OrchJobMemoryUsage { ULONG64 JobMemory; ULONG64 PeakJobMemoryUsed; };

int proc_poll(const ProcHandle &h, ProcStatus &st)
{
    st = ProcStatus();
    if (!h.job) return -1;
    JOBOBJECT_BASIC_ACCOUNTING_INFORMATION acc;
    if (!QueryInformationJobObject(h.job, JobObjectBasicAccountingInformation, &acc, sizeof acc, nullptr)) return -1;
    st.processes = acc.ActiveProcesses;
    st.alive = acc.ActiveProcesses > 0;
    st.cpu_seconds = (double)(acc.TotalUserTime.QuadPart + acc.TotalKernelTime.QuadPart) * 1e-7;
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION li;
    if (QueryInformationJobObject(h.job, JobObjectExtendedLimitInformation, &li, sizeof li, nullptr)) st.mem_peak = li.PeakJobMemoryUsed;
    OrchJobMemoryUsage mu;
    if (QueryInformationJobObject(h.job, (JOBOBJECTINFOCLASS)28, &mu, sizeof mu, nullptr)) { st.mem_now = mu.JobMemory; if (mu.PeakJobMemoryUsed > st.mem_peak) st.mem_peak = mu.PeakJobMemoryUsed; }
    else st.mem_now = st.mem_peak;
    return 0;
}

int proc_kill(const ProcHandle &h, uint32_t code)
{
    return h.job && TerminateJobObject(h.job, code) ? 0 : -1;
}

int proc_set_mem_limit(const ProcHandle &h, uint64_t bytes, std::string &err)
{
    if (!h.job) { err = "the job object is not open"; return -1; }
    if (!bytes) { err = "a cap of 0 bytes"; return -1; }
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION li;
    ZeroMemory(&li, sizeof li);
    if (!QueryInformationJobObject(h.job, JobObjectExtendedLimitInformation, &li, sizeof li, nullptr)) {
        err = "cannot read the job object's limits (error " + std::to_string(GetLastError()) + ")";
        return -1;
    }
    li.BasicLimitInformation.LimitFlags |= JOB_OBJECT_LIMIT_JOB_MEMORY;     /* the priority class and the rest stay */
    li.JobMemoryLimit = (SIZE_T)bytes;
    if (!SetInformationJobObject(h.job, JobObjectExtendedLimitInformation, &li, sizeof li)) {
        err = "the job object refused the cap (error " + std::to_string(GetLastError()) + ")";
        return -1;
    }
    return 0;
}

int proc_mem_limit(const ProcHandle &h, uint64_t &bytes)
{
    bytes = 0;
    if (!h.job) return -1;
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION li;
    ZeroMemory(&li, sizeof li);
    if (!QueryInformationJobObject(h.job, JobObjectExtendedLimitInformation, &li, sizeof li, nullptr)) return -1;
    bytes = (li.BasicLimitInformation.LimitFlags & JOB_OBJECT_LIMIT_JOB_MEMORY) ? (uint64_t)li.JobMemoryLimit : 0;
    return 0;
}

int proc_adopt(const std::string &job_name, uint64_t completion_key, ProcHandle &h)
{
    (void)completion_key;   /* a job keeps the port it was first given; adopted jobs are polled */
    h = ProcHandle();
    HANDLE job = OpenJobObjectW(JOB_OBJECT_ALL_ACCESS, FALSE, widen(job_name).c_str());
    if (!job) return -1;
    h.job = job;
    return 0;
}

void proc_close(ProcHandle &h)
{
    if (h.process) CloseHandle(h.process);
    if (h.job) CloseHandle(h.job);
    h = ProcHandle();
}

int proc_read_exit(const std::string &exit_path, uint32_t &code, double *cpu_s)
{
    std::string text;
    if (cpu_s) *cpu_s = -1;
    if (exit_path.empty() || !store_read(exit_path, text)) return -1;
    Json j;
    if (json_parse(text, j) || !j.get("exit_code")) return -1;
    code = (uint32_t)j.i64("exit_code");
    if (cpu_s) *cpu_s = j.num("cpu_s", -1);
    return 0;
}

bool proc_next_event(uint64_t &key, ProcEvent &ev)
{
    HANDLE port = completion_port();
    if (!port) return false;
    for (;;) {
        DWORD msg = 0;
        ULONG_PTR k = 0;
        LPOVERLAPPED ov = nullptr;
        if (!GetQueuedCompletionStatus(port, &msg, &k, &ov, 0)) return false;
        key = (uint64_t)k;
        if (msg == JOB_OBJECT_MSG_JOB_MEMORY_LIMIT) { ev = PROC_EVENT_MEMORY_LIMIT; return true; }
        if (msg == JOB_OBJECT_MSG_ACTIVE_PROCESS_ZERO) { ev = PROC_EVENT_EMPTY; return true; }
    }
}

int proc_external_open(uint32_t pid, uint64_t expect_created, void *&handle, uint64_t &created)
{
    handle = nullptr;
    created = 0;
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, FALSE, pid);
    if (!h) return -1;
    FILETIME c, e, k, u;
    if (!GetProcessTimes(h, &c, &e, &k, &u)) { CloseHandle(h); return -1; }
    uint64_t t = ((uint64_t)c.dwHighDateTime << 32) | c.dwLowDateTime;
    if (expect_created && t != expect_created) { CloseHandle(h); return -1; }
    handle = h;
    created = t;
    return 0;
}

int proc_external_poll(void *handle, bool &alive, uint32_t &exit_code)
{
    alive = false;
    exit_code = 0;
    if (!handle) return -1;
    DWORD w = WaitForSingleObject((HANDLE)handle, 0);
    if (w == WAIT_TIMEOUT) { alive = true; return 0; }
    DWORD code = 0;
    if (!GetExitCodeProcess((HANDLE)handle, &code)) return -1;
    exit_code = code;
    return 0;
}

void proc_external_close(void *&handle)
{
    if (handle) CloseHandle((HANDLE)handle);
    handle = nullptr;
}

int proc_table(ProcTable &t)
{
    t.pid_parent.clear();
    t.names.clear();
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap == INVALID_HANDLE_VALUE) return -1;
    PROCESSENTRY32W pe;
    pe.dwSize = sizeof pe;
    for (BOOL ok = Process32FirstW(snap, &pe); ok; ok = Process32NextW(snap, &pe)) {
        t.pid_parent.push_back({pe.th32ProcessID, pe.th32ParentProcessID});
        t.names.push_back(narrow(pe.szExeFile));
    }
    CloseHandle(snap);
    return 0;
}

static uint64_t created_of(uint32_t pid)
{
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!h) return 0;
    FILETIME c, e, k, u;
    uint64_t t = GetProcessTimes(h, &c, &e, &k, &u) ? ((uint64_t)c.dwHighDateTime << 32) | c.dwLowDateTime : 0;
    CloseHandle(h);
    return t;
}

/* root and its descendants, root first. Windows never re-parents, so a process whose recorded parent pid is in the
 * tree but that is OLDER than that parent belonged to an earlier holder of the pid: not ours, never counted or killed */
static std::vector<uint32_t> tree_of(const ProcTable &t, uint32_t root)
{
    std::vector<std::pair<uint32_t, uint64_t>> tree{{root, created_of(root)}};
    if (!tree[0].second) return {};
    for (size_t i = 0; i < tree.size(); i++)
        for (const auto &pp : t.pid_parent) {
            if (pp.second != tree[i].first || pp.first == tree[i].first || pp.first == 0) continue;
            bool seen = false;
            for (const auto &x : tree) seen = seen || x.first == pp.first;
            if (seen) continue;
            uint64_t c = created_of(pp.first);
            if (c && c >= tree[i].second) tree.push_back({pp.first, c});
        }
    std::vector<uint32_t> pids;
    for (const auto &x : tree) pids.push_back(x.first);
    return pids;
}

uint64_t proc_tree_private(const ProcTable &t, uint32_t root)
{
    uint64_t total = 0;
    for (uint32_t pid : tree_of(t, root)) {
        HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
        if (!h) continue;
        PROCESS_MEMORY_COUNTERS_EX pmc;
        pmc.cb = sizeof pmc;
        if (GetProcessMemoryInfo(h, (PROCESS_MEMORY_COUNTERS *)&pmc, sizeof pmc)) total += pmc.PrivateUsage;
        CloseHandle(h);
    }
    return total;
}

uint32_t proc_ancestor_in(const ProcTable &t, uint32_t pid, const std::vector<uint32_t> &roots)
{
    uint32_t cur = pid;
    uint64_t cur_created = created_of(cur);
    for (int depth = 0; cur && cur_created && depth < 64; depth++) {
        if (std::find(roots.begin(), roots.end(), cur) != roots.end()) return cur;
        uint32_t parent = 0;
        for (const auto &pp : t.pid_parent) if (pp.first == cur) { parent = pp.second; break; }
        if (!parent || parent == cur) return 0;
        uint64_t pc = created_of(parent);
        if (!pc || pc > cur_created) return 0;     /* gone, or a later holder of the parent's pid */
        cur = parent;
        cur_created = pc;
    }
    return 0;
}

int proc_kill_tree(uint32_t root, uint32_t code)
{
    ProcTable t;
    if (proc_table(t)) return 0;
    std::vector<uint32_t> tree = tree_of(t, root);
    int killed = 0;
    for (size_t i = tree.size(); i-- > 0;) {
        HANDLE h = OpenProcess(PROCESS_TERMINATE, FALSE, tree[i]);
        if (!h) continue;
        killed += TerminateProcess(h, code) ? 1 : 0;
        CloseHandle(h);
    }
    return killed;
}

int proc_kill_tree_checked(uint32_t root, uint64_t expect_created, uint32_t code)
{
    if (!root || !expect_created || created_of(root) != expect_created) return -1;
    return proc_kill_tree(root, code);
}

std::vector<std::pair<uint32_t, std::string>> proc_tree_names(uint32_t root, uint64_t expect_created)
{
    std::vector<std::pair<uint32_t, std::string>> out;
    ProcTable t;
    if (!root || (expect_created && created_of(root) != expect_created) || proc_table(t)) return out;
    for (uint32_t pid : tree_of(t, root)) {
        std::string name;
        for (size_t i = 0; i < t.pid_parent.size(); i++) if (t.pid_parent[i].first == pid) { name = t.names[i]; break; }
        out.push_back({pid, name});
    }
    return out;
}

std::vector<uint32_t> proc_tree_pids(const ProcTable &t, uint32_t root)
{
    return root ? tree_of(t, root) : std::vector<uint32_t>();
}

int proc_job_pids(const ProcHandle &h, std::vector<uint32_t> &pids)
{
    pids.clear();
    if (!h.job) return -1;
    std::vector<unsigned char> buf(sizeof(JOBOBJECT_BASIC_PROCESS_ID_LIST) + 255 * sizeof(ULONG_PTR));
    for (int round = 0; round < 4; round++) {
        JOBOBJECT_BASIC_PROCESS_ID_LIST *ids = (JOBOBJECT_BASIC_PROCESS_ID_LIST *)buf.data();
        ZeroMemory(buf.data(), buf.size());
        if (QueryInformationJobObject(h.job, JobObjectBasicProcessIdList, ids, (DWORD)buf.size(), nullptr)) {
            for (DWORD k = 0; k < ids->NumberOfProcessIdsInList; k++) pids.push_back((uint32_t)ids->ProcessIdList[k]);
            return 0;
        }
        if (GetLastError() != ERROR_MORE_DATA) return -1;
        size_t want = (size_t)ids->NumberOfAssignedProcesses + 64;       /* more joined meanwhile: room to spare */
        buf.assign(sizeof(JOBOBJECT_BASIC_PROCESS_ID_LIST) + want * sizeof(ULONG_PTR), 0);
    }
    return -1;
}

/* ---- a card's live load: NVML ---------------------------------------------------------------------------------- */

namespace {
/* the few entry points of nvml.h used here (R450 and later; x64 has one calling convention) */
typedef int (*NvmlInitFn)(void);
typedef const char *(*NvmlErrorStringFn)(int);
typedef int (*NvmlByUuidFn)(const char *, void **);
typedef int (*NvmlByIndexFn)(unsigned int, void **);
struct NvmlUtilization { unsigned int gpu, memory; };
struct NvmlMemory { unsigned long long total, free, used; };
typedef int (*NvmlUtilizationFn)(void *, NvmlUtilization *);
typedef int (*NvmlMemoryFn)(void *, NvmlMemory *);
typedef int (*NvmlProcessesFn)(void *, unsigned int *, void *);
constexpr int kNvmlSuccess = 0, kNvmlInsufficientSize = 7;
/* a process-list entry is nvmlProcessInfo_v1_t {pid, usedGpuMemory} = 16 bytes for the original call and
 * nvmlProcessInfo_t {pid, usedGpuMemory, gpuInstanceId, computeInstanceId} = 24 bytes for _v2 and _v3. The buffer gets
 * kNvmlSlotBytes per entry, more than any of them, so a driver whose entries are bigger than assumed never writes past
 * it; what it filled is read at the assumed size, and a list that does not read as Windows process ids (multiples of 4,
 * never 0) is not used. */
constexpr size_t kNvmlSlotBytes = 64;

struct Nvml {
    bool tried = false, ok = false;
    std::string error;
    NvmlErrorStringFn error_string = nullptr;
    NvmlByUuidFn by_uuid = nullptr;
    NvmlByIndexFn by_index = nullptr;
    NvmlUtilizationFn utilization = nullptr;
    NvmlMemoryFn memory = nullptr;
    NvmlProcessesFn processes = nullptr;
    size_t process_bytes = 0;               /* the entry size of the process call found */
    std::map<std::string, void *> devices;  /* "uuid:<..>" / "index:<n>" -> its handle */
};
std::mutex g_nvml_mu;
Nvml g_nvml;

std::string nvml_error(int rc)
{
    const char *s = g_nvml.error_string ? g_nvml.error_string(rc) : nullptr;
    return "NVML error " + std::to_string(rc) + (s && *s ? std::string(": ") + s : std::string());
}

/* load and initialise NVML once per process; the caller holds g_nvml_mu */
bool nvml_ready()
{
    if (g_nvml.tried) return g_nvml.ok;
    g_nvml.tried = true;
    HMODULE dll = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!dll) dll = LoadLibraryExW(L"C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvml.dll", nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!dll) { g_nvml.error = "nvml.dll not found (no NVIDIA driver)"; return false; }
    NvmlInitFn init = (NvmlInitFn)(void *)GetProcAddress(dll, "nvmlInit_v2");
    if (!init) init = (NvmlInitFn)(void *)GetProcAddress(dll, "nvmlInit");
    g_nvml.error_string = (NvmlErrorStringFn)(void *)GetProcAddress(dll, "nvmlErrorString");
    g_nvml.by_uuid = (NvmlByUuidFn)(void *)GetProcAddress(dll, "nvmlDeviceGetHandleByUUID");
    g_nvml.by_index = (NvmlByIndexFn)(void *)GetProcAddress(dll, "nvmlDeviceGetHandleByIndex_v2");
    if (!g_nvml.by_index) g_nvml.by_index = (NvmlByIndexFn)(void *)GetProcAddress(dll, "nvmlDeviceGetHandleByIndex");
    g_nvml.utilization = (NvmlUtilizationFn)(void *)GetProcAddress(dll, "nvmlDeviceGetUtilizationRates");
    g_nvml.memory = (NvmlMemoryFn)(void *)GetProcAddress(dll, "nvmlDeviceGetMemoryInfo");
    const char *const calls[] = {"nvmlDeviceGetComputeRunningProcesses_v3", "nvmlDeviceGetComputeRunningProcesses_v2",
                                 "nvmlDeviceGetComputeRunningProcesses"};
    const size_t bytes[] = {24, 24, 16};
    for (int k = 0; k < 3 && !g_nvml.processes; k++) {
        g_nvml.processes = (NvmlProcessesFn)(void *)GetProcAddress(dll, calls[k]);
        g_nvml.process_bytes = bytes[k];
    }
    if (!init || !g_nvml.by_index || !g_nvml.utilization || !g_nvml.memory) {
        g_nvml.error = "nvml.dll lacks the calls used here";
        return false;
    }
    int rc = init();
    if (rc != kNvmlSuccess) { g_nvml.error = "nvmlInit: " + nvml_error(rc); return false; }
    g_nvml.ok = true;
    return true;
}
}  // namespace

int gpu_load(const std::string &uuid, int index, GpuLoad &out)
{
    out = GpuLoad();
    std::lock_guard<std::mutex> g(g_nvml_mu);
    if (!nvml_ready()) { out.error = g_nvml.error; return -1; }
    std::string key = !uuid.empty() && g_nvml.by_uuid ? "uuid:" + uuid : "index:" + std::to_string(index);
    void *dev = nullptr;
    auto it = g_nvml.devices.find(key);
    if (it != g_nvml.devices.end()) dev = it->second;
    else {
        int rc = key[0] == 'u' ? g_nvml.by_uuid(uuid.c_str(), &dev) : g_nvml.by_index((unsigned int)index, &dev);
        if (rc != kNvmlSuccess || !dev) { out.error = "no card " + key + ": " + nvml_error(rc); return -1; }
        g_nvml.devices[key] = dev;
    }
    NvmlUtilization u = {0, 0};
    int rc = g_nvml.utilization(dev, &u);
    if (rc != kNvmlSuccess) { out.error = "utilization: " + nvml_error(rc); return -1; }
    out.util_pct = u.gpu;
    out.mem_util_pct = u.memory;
    NvmlMemory m = {0, 0, 0};
    if (g_nvml.memory(dev, &m) == kNvmlSuccess) {
        out.mem_used_gb = (double)m.used / (1024.0 * 1024.0 * 1024.0);
        out.mem_total_gb = (double)m.total / (1024.0 * 1024.0 * 1024.0);
    }
    if (g_nvml.processes) {
        unsigned int count = 256;
        std::vector<unsigned char> buf;
        for (int round = 0; round < 3; round++) {
            buf.assign((size_t)count * kNvmlSlotBytes, 0);
            unsigned int n = count;
            rc = g_nvml.processes(dev, &n, buf.data());
            if (rc == kNvmlInsufficientSize && n > count && n < 65536) { count = n + 16; continue; }
            if (rc != kNvmlSuccess || n > count) break;
            std::vector<uint32_t> pids;
            bool plausible = true;
            for (unsigned int k = 0; k < n; k++) {
                uint32_t pid = 0;
                std::memcpy(&pid, buf.data() + (size_t)k * g_nvml.process_bytes, sizeof pid);
                plausible = plausible && pid != 0 && pid % 4 == 0;
                pids.push_back(pid);
            }
            if (plausible) { out.compute_pids = pids; out.compute_pids_ok = true; }
            break;
        }
    }
    out.ok = true;
    return 0;
}

/* ProcessCommandLineInformation (60, Windows 8.1+) through ntdll's NtQueryInformationProcess */
struct OrchUnicodeString { USHORT Length; USHORT MaximumLength; PWSTR Buffer; };
typedef LONG(NTAPI *OrchNtQueryInformationProcess)(HANDLE, ULONG, PVOID, ULONG, PULONG);

static bool command_line_of(uint32_t pid, std::wstring &out)
{
    static OrchNtQueryInformationProcess q =
        (OrchNtQueryInformationProcess)(void *)GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtQueryInformationProcess");
    out.clear();
    if (!q) return false;
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!h) return false;
    ULONG len = 0;
    q(h, 60, nullptr, 0, &len);
    bool ok = false;
    if (len > 0 && len < (1u << 20)) {
        std::vector<unsigned char> buf(len);
        if (q(h, 60, buf.data(), len, &len) >= 0) {
            const OrchUnicodeString *us = (const OrchUnicodeString *)buf.data();
            if (us->Buffer && us->Length) { out.assign(us->Buffer, us->Length / sizeof(wchar_t)); ok = true; }
        }
    }
    CloseHandle(h);
    return ok;
}

static std::wstring lower(std::wstring s)
{
    for (auto &c : s) c = (wchar_t)towlower(c);
    return s;
}

int proc_find_shim(const std::string &exit_path, uint32_t &pid)
{
    pid = 0;
    std::wstring want = lower(widen(exit_path));
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap == INVALID_HANDLE_VALUE) return -1;
    PROCESSENTRY32W pe;
    pe.dwSize = sizeof pe;
    int rc = -1;
    for (BOOL ok = Process32FirstW(snap, &pe); ok && rc; ok = Process32NextW(snap, &pe)) {
        if (_wcsicmp(pe.szExeFile, L"orchestrator.exe") != 0) continue;
        std::wstring cmd;
        if (!command_line_of(pe.th32ProcessID, cmd)) continue;
        cmd = lower(cmd);
        if (cmd.find(L" shim ") != std::wstring::npos && cmd.find(want) != std::wstring::npos) { pid = pe.th32ProcessID; rc = 0; }
    }
    CloseHandle(snap);
    return rc;
}

static void write_exit(const std::string &exit_path, uint32_t code, const char *note)
{
    char buf[256];
    std::snprintf(buf, sizeof buf, "{\"exit_code\":%u,\"ended\":\"%s\",\"note\":\"%s\"}\n", code, now_iso().c_str(), note);
    /* flushed before the rename: a power cut right after the job ends cannot leave a zero-filled exit file, which
     * would turn a finished job into a lost one */
    std::string err;
    for (int k = 0; k < 5 && !store_write_atomic(exit_path, buf, err); k++) Sleep((DWORD)(200 * (k + 1)));
}

int proc_shim_main(const std::string &exit_path, const std::wstring &command_line)
{
    /* the shim holds a handle to its job object (duplicated in by proc_launch), keeping the object's name alive */
    STARTUPINFOW si;
    ZeroMemory(&si, sizeof si);
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    si.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE);
    si.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    PROCESS_INFORMATION pi;
    ZeroMemory(&pi, sizeof pi);
    std::wstring buf = command_line;
    if (!CreateProcessW(nullptr, &buf[0], nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
        DWORD e = GetLastError();
        std::fprintf(stderr, "[orchestrator shim] cannot start the command (error %lu)\n", e);
        write_exit(exit_path, 9009, "command did not start");
        return 9009;
    }
    CloseHandle(pi.hThread);
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 0;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hProcess);
    write_exit(exit_path, code, "exited");
    return (int)code;
}

int sys_mem(SysMem &m)
{
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof ms;
    if (!GlobalMemoryStatusEx(&ms)) return -1;
    m.commit_total = ms.ullTotalPageFile;
    m.commit_free = ms.ullAvailPageFile;
    m.phys_total = ms.ullTotalPhys;
    m.phys_free = ms.ullAvailPhys;
    return 0;
}

int sys_cores()
{
    DWORD n = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    return n ? (int)n : 1;
}

double sys_boot_epoch()
{
    /* the tick count runs through sleep and hibernation, so this is the boot itself */
    return (double)time(nullptr) - (double)GetTickCount64() / 1000.0;
}

std::string now_iso()
{
    time_t t = time(nullptr);
    struct tm g;
    gmtime_s(&g, &t);
    char buf[32];
    strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%SZ", &g);
    return buf;
}

double now_seconds()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static std::string read_all(const std::string &path)
{
    FILE *f = _wfopen(widen(path).c_str(), L"rb");
    if (!f) return std::string();
    std::string text;
    char buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, n);
    fclose(f);
    return text;
}

static bool wait_done(const ProcHandle &h, double seconds)
{
    double end = now_seconds() + seconds;
    while (now_seconds() < end) {
        ProcStatus st;
        if (proc_poll(h, st) == 0 && !st.alive) return true;
        Sleep(20);
    }
    return false;
}

int proc_selftest(const std::string &self_exe)
{
    int fails = 0;
    /* quoting: CommandLineToArgvW gives every argument back */
    const wchar_t *args[] = {L"plain", L"with space", L"quote\"inside", L"trailing\\", L"back\\\\slash \\\"q", L""};
    std::wstring line = L"prog";
    for (const wchar_t *a : args) { line += L' '; line += proc_quote(a); }
    int argc = 0;
    LPWSTR *argv = CommandLineToArgvW(line.c_str(), &argc);
    if (!argv || argc != 7) fails++;
    else for (int i = 0; i < 6; i++) fails += wcscmp(argv[i + 1], args[i]) != 0;
    if (argv) LocalFree(argv);
    wchar_t tmp_dir[MAX_PATH];
    GetTempPathW(MAX_PATH, tmp_dir);
    std::string dir = narrow(tmp_dir) + "orch_selftest_" + std::to_string(GetCurrentProcessId());
    CreateDirectoryW(widen(dir).c_str(), nullptr);
    struct Case { const char *name; std::vector<std::string> argv; uint64_t cap; int expect_exit; const char *expect_log; };
    Case cases[] = {
        {"exit", {self_exe, "testchild", "exit", "7"}, 0, 7, "testchild exit 7"},
        {"env", {self_exe, "testchild", "env", "ORCH_SELFTEST_VALUE"}, 0, 0, "ORCH_SELFTEST_VALUE=hello world"},
        {"cap", {self_exe, "testchild", "alloc", "400"}, (uint64_t)96 << 20, 3, "allocation failed"},
    };
    uint64_t key = 0xA000;
    for (const Case &c : cases) {
        ProcSpec spec;
        spec.argv = c.argv;
        spec.log_path = dir + "\\" + c.name + ".log";
        spec.exit_path = dir + "\\" + c.name + ".exit.json";
        spec.job_name = "Local\\vesuvius_orch_selftest_" + std::to_string(GetCurrentProcessId()) + "_" + c.name;
        spec.mem_cap = c.cap;
        spec.completion_key = ++key;
        spec.env.push_back({"ORCH_SELFTEST_VALUE", "hello world"});
        ProcHandle h;
        std::string err;
        if (proc_launch(spec, h, err)) { std::fprintf(stderr, "  orch_proc %s: launch failed: %s\n", c.name, err.c_str()); fails++; continue; }
        bool done = wait_done(h, 30);
        uint32_t code = 0xFFFFFFFF;
        bool exited = proc_read_exit(spec.exit_path, code) == 0;
        std::string log = read_all(spec.log_path);
        bool bad = !done || !exited || (int)code != c.expect_exit || log.find(c.expect_log) == std::string::npos;
        if (bad) std::fprintf(stderr, "  orch_proc %s: done %d exited %d code %u log '%s'\n", c.name, done, exited, code, log.c_str());
        fails += bad;
        proc_close(h);
    }
    /* the completion port saw the memory limit and the jobs ending */
    int empties = 0, limits = 0;
    uint64_t k = 0;
    ProcEvent ev;
    while (proc_next_event(k, ev)) { if (ev == PROC_EVENT_EMPTY) empties++; if (ev == PROC_EVENT_MEMORY_LIMIT) limits++; }
    if (empties < 3 || limits < 1) { std::fprintf(stderr, "  orch_proc events: %d ended, %d memory limits\n", empties, limits); fails++; }
    /* kill: a sleeping child dies with the job */
    {
        ProcSpec spec;
        spec.argv = {self_exe, "testchild", "sleep", "60"};
        spec.log_path = dir + "\\kill.log";
        spec.exit_path = dir + "\\kill.exit.json";
        spec.job_name = "Local\\vesuvius_orch_selftest_" + std::to_string(GetCurrentProcessId()) + "_kill";
        spec.completion_key = ++key;
        ProcHandle h;
        std::string err;
        if (proc_launch(spec, h, err)) fails++;
        else {
            Sleep(300);
            ProcStatus st;
            bool alive = proc_poll(h, st) == 0 && st.alive && st.processes >= 2;   /* the shim and the child */
            ProcHandle again;
            bool adopt = proc_adopt(spec.job_name, 0, again) == 0;
            proc_close(again);
            proc_kill(h, 15);
            bool gone = wait_done(h, 10);
            if (!alive || !adopt || !gone) { std::fprintf(stderr, "  orch_proc kill: alive %d adopt %d gone %d\n", alive, adopt, gone); fails++; }
            proc_close(h);
        }
    }
    SysMem m;
    fails += sys_mem(m) != 0 || m.commit_total == 0 || sys_cores() < 1;
    std::fprintf(stderr, "  orch_proc selftest: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

ProcCaps proc_caps()
{
    ProcCaps c;
    c.hard_cap = true;
    c.envelope = true;
    c.stranger_exit_code = true;
    return c;
}

int proc_child_start(const std::vector<std::string> &argv, const std::string &out_path, ProcChild &c)
{
    c = ProcChild();
    if (argv.empty()) return -1;
    std::wstring cmd;
    for (size_t i = 0; i < argv.size(); i++) { if (i) cmd += L' '; cmd += proc_quote(widen(argv[i])); }
    STARTUPINFOW si;
    ZeroMemory(&si, sizeof si);
    si.cb = sizeof si;
    HANDLE out = INVALID_HANDLE_VALUE;
    if (!out_path.empty()) {
        SECURITY_ATTRIBUTES sa = {sizeof sa, nullptr, TRUE};
        out = CreateFileW(widen(out_path).c_str(), FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, &sa,
                          OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (out == INVALID_HANDLE_VALUE) return -1;
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdOutput = out;
        si.hStdError = out;
    }
    PROCESS_INFORMATION pi;
    ZeroMemory(&pi, sizeof pi);
    BOOL ok = CreateProcessW(nullptr, &cmd[0], nullptr, nullptr, out != INVALID_HANDLE_VALUE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    if (out != INVALID_HANDLE_VALUE) CloseHandle(out);
    if (!ok) return -1;
    CloseHandle(pi.hThread);
    c.handle = pi.hProcess;
    c.pid = pi.dwProcessId;
    return 0;
}

bool proc_child_wait(ProcChild &c, double seconds, uint32_t *code)
{
    if (!c.handle || WaitForSingleObject((HANDLE)c.handle, (DWORD)(seconds * 1000)) != WAIT_OBJECT_0) return false;
    DWORD x = 0;
    if (code) *code = GetExitCodeProcess((HANDLE)c.handle, &x) ? (uint32_t)x : PROC_EXIT_UNKNOWN;
    return true;
}

void proc_child_kill(ProcChild &c)
{
    if (c.handle && WaitForSingleObject((HANDLE)c.handle, 0) == WAIT_TIMEOUT) TerminateProcess((HANDLE)c.handle, 0);
}

void proc_child_close(ProcChild &c)
{
    if (c.handle) CloseHandle((HANDLE)c.handle);
    c = ProcChild();
}

}  // namespace orch

#endif  /* _WIN32 */
