/* orch_proc_posix -- supervised processes on Linux: orch_proc.cpp's twin (the toolchain port, 2026-10-13).
 *
 * A job is the session and process tree of its SHIM (`orchestrator shim <exit_path> <program> <args>...`):
 * - The shim is started through an intermediate process that exits at once, so it is never the orchestrator's
 *   child: it outlives the orchestrator as a job object does, and the jobs a restarted orchestrator re-opens are
 *   supervised exactly as the ones it starts.
 * - It leads a new session (no terminal reaches it) at nice 10 (Windows: below normal), and it is the SUBREAPER of
 *   everything the command starts: an orphan comes back to the shim instead of to init, so the shim's descendants
 *   are the whole job and the shim lives until the last of them ends (a job object's last process).
 * - It writes the command's exit code to the exit file as soon as the command ends: 128 + the signal when a signal
 *   ended it, 127 when it could not start.
 * - The job's NAME is the path of its JOB FILE: the shim's pid, its start time (clock ticks since boot, from
 *   /proc/<pid>/stat), the boot (/proc/sys/kernel/random/boot_id) and the cap. Pid, start and boot identify the
 *   shim across pid reuse and reboots. The launch writes it, a cap change rewrites it, proc_adopt reads it.
 * - Memory = the resident + swapped anonymous memory (RssAnon + VmSwap) of the tree: what the job uses, where
 *   Windows counts what it commits. The cap is polled: over it at two polls in a row, every process of the job but
 *   the shim is killed (SIGKILL); the shim records the signal, the job's log says why and the next poll posts the
 *   memory-limit event. Nothing fails an allocation the way a job object does (proc_caps().hard_cap is false).
 * - No CPU envelope (proc_caps().envelope is false): CPU admission counts the jobs' claims.
 * It reads /proc, so it is Linux's. */

#ifndef _WIN32

#include "orch_proc.h"
#include "orch_json.h"
#include "orch_store.h"
#include "orch_sys.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <thread>

#include <dirent.h>
#include <fcntl.h>
#include <sched.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/prctl.h>
#include <sys/syscall.h>
#endif

extern char **environ;

namespace orch {

/* ---- /proc -------------------------------------------------------------------------- */

struct PInfo {
    uint32_t pid = 0, ppid = 0;
    char state = '?';
    uint64_t start = 0;              /* clock ticks since boot */
    uint64_t cpu_ticks = 0;          /* utime + stime + cutime + cstime */
    std::string name;
};

static bool read_small(const char *path, char *buf, size_t size, size_t &n)
{
    n = 0;
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    while (n + 1 < size) {
        ssize_t k = read(fd, buf + n, size - 1 - n);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) break;
        n += (size_t)k;
    }
    close(fd);
    buf[n] = 0;
    return n > 0;
}

/* /proc/<pid>/stat: "pid (comm) state ppid ...": comm may hold spaces and parentheses, so the fields start after the
 * last ')' */
static bool read_stat(uint32_t pid, PInfo &p)
{
    char path[64], buf[1024];
    size_t n = 0;
    std::snprintf(path, sizeof path, "/proc/%u/stat", pid);
    if (!read_small(path, buf, sizeof buf, n)) return false;
    char *open_paren = std::strchr(buf, '('), *close_paren = std::strrchr(buf, ')');
    if (!open_paren || !close_paren || close_paren < open_paren || close_paren[1] == 0) return false;
    char state = 0;
    unsigned ppid = 0, flags = 0;
    int pgrp = 0, session = 0, tty = 0, tpgid = 0;
    unsigned long minflt = 0, cminflt = 0, majflt = 0, cmajflt = 0, utime = 0, stime = 0;
    long cutime = 0, cstime = 0, priority = 0, nice = 0, threads = 0, itreal = 0;
    unsigned long long start = 0;
    if (std::sscanf(close_paren + 2, "%c %u %d %d %d %d %u %lu %lu %lu %lu %lu %lu %ld %ld %ld %ld %ld %ld %llu", &state, &ppid, &pgrp,
                    &session, &tty, &tpgid, &flags, &minflt, &cminflt, &majflt, &cmajflt, &utime, &stime, &cutime, &cstime, &priority,
                    &nice, &threads, &itreal, &start) != 20)
        return false;
    p.pid = pid;
    p.ppid = ppid;
    p.state = state;
    p.start = start;
    p.cpu_ticks = (uint64_t)utime + (uint64_t)stime + (uint64_t)std::max(0L, cutime) + (uint64_t)std::max(0L, cstime);
    p.name.assign(open_paren + 1, (size_t)(close_paren - open_paren - 1));
    return true;
}

static bool dead_state(char s) { return s == 'Z' || s == 'X' || s == 'x'; }

/* a live process with this pid and start time */
static bool running(uint32_t pid, uint64_t start, PInfo *out = nullptr)
{
    PInfo p;
    if (!pid || !read_stat(pid, p) || p.start != start || dead_state(p.state)) return false;
    if (out) *out = p;
    return true;
}

/* the private memory a process uses: resident anonymous + swapped */
static uint64_t private_bytes(uint32_t pid)
{
    char path[64], buf[8192];
    size_t n = 0;
    std::snprintf(path, sizeof path, "/proc/%u/status", pid);
    if (!read_small(path, buf, sizeof buf, n)) return 0;
    uint64_t kb = 0;
    for (const char *key : {"\nRssAnon:", "\nVmSwap:"}) {
        const char *at = std::strstr(buf, key);
        if (at) kb += std::strtoull(at + std::strlen(key), nullptr, 10);
    }
    return kb * 1024;
}

static long clock_ticks()
{
    static const long t = sysconf(_SC_CLK_TCK);
    return t > 0 ? t : 100;
}

static const std::string &boot_id()
{
    static const std::string id = [] {
        char buf[128];
        size_t n = 0;
        std::string s = read_small("/proc/sys/kernel/random/boot_id", buf, sizeof buf, n) ? std::string(buf, n) : std::string();
        while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
        return s;
    }();
    return id;
}

/* a process's identity (ProcHandle::created): its start time in this boot, with the boot in the top bits, so a pid and
 * start time seen before a reboot never match one after it */
static uint64_t token(uint64_t start)
{
    uint32_t h = 2166136261u;
    for (char c : boot_id()) { h ^= (uint8_t)c; h *= 16777619u; }
    return ((uint64_t)(h & 0xFFFFFFu) << 40) | (start & ((1ull << 40) - 1));
}

/* ---- the process table ----------------------------------------------------------- */

struct Snapshot {
    std::vector<PInfo> procs;
    std::map<uint32_t, size_t> index;                       /* pid -> procs[] */
    std::map<uint32_t, std::vector<uint32_t>> children;     /* ppid -> pids */
    double at = 0;
};

static void take_snapshot(Snapshot &s)
{
    s = Snapshot();
    s.at = now_seconds();
    DIR *d = opendir("/proc");
    if (!d) return;
    while (struct dirent *e = readdir(d)) {
        char *end = nullptr;
        unsigned long pid = std::strtoul(e->d_name, &end, 10);
        if (!pid || !end || *end) continue;
        PInfo p;
        if (read_stat((uint32_t)pid, p)) s.procs.push_back(p);
    }
    closedir(d);
    for (size_t i = 0; i < s.procs.size(); i++) {
        s.index[s.procs[i].pid] = i;
        s.children[s.procs[i].ppid].push_back(s.procs[i].pid);
    }
}

static std::mutex g_snap_mu;
static std::shared_ptr<const Snapshot> g_snap;

/* the table every job of one tick is polled against: at most max_age seconds old (a full read of /proc per job and
 * tick would cost more than the rest of the tick) */
static std::shared_ptr<const Snapshot> snapshot(double max_age)
{
    std::lock_guard<std::mutex> g(g_snap_mu);
    if (!g_snap || now_seconds() - g_snap->at > max_age) {
        auto s = std::make_shared<Snapshot>();
        take_snapshot(*s);
        g_snap = s;
    }
    return g_snap;
}

/* root's descendants in s, parents before children (root not included). A child never starts before its parent */
static std::vector<uint32_t> descendants(const Snapshot &s, uint32_t root)
{
    std::vector<uint32_t> out;
    std::set<uint32_t> seen{root};
    std::vector<uint32_t> frontier{root};
    while (!frontier.empty()) {
        std::vector<uint32_t> next;
        for (uint32_t parent : frontier) {
            auto kids = s.children.find(parent);
            if (kids == s.children.end()) continue;
            auto pi = s.index.find(parent);
            uint64_t parent_start = pi == s.index.end() ? 0 : s.procs[pi->second].start;
            for (uint32_t kid : kids->second) {
                if (!seen.insert(kid).second) continue;
                auto ki = s.index.find(kid);
                if (ki == s.index.end() || s.procs[ki->second].start < parent_start) continue;
                out.push_back(kid);
                next.push_back(kid);
            }
        }
        frontier.swap(next);
    }
    return out;
}

struct TreeUse { uint64_t mem = 0, cpu_ticks = 0; uint32_t processes = 0; };

/* the memory and CPU of root (known live: `r`) and its descendants in s */
static TreeUse tree_use(const Snapshot &s, const PInfo &r)
{
    TreeUse u;
    u.mem = private_bytes(r.pid);
    u.cpu_ticks = r.cpu_ticks;
    u.processes = 1;
    for (uint32_t pid : descendants(s, r.pid)) {
        const PInfo &p = s.procs[s.index.at(pid)];
        u.cpu_ticks += p.cpu_ticks;                       /* an unreaped child's time is not yet its parent's */
        if (dead_state(p.state)) continue;
        u.mem += private_bytes(pid);
        u.processes++;
    }
    return u;
}

/* SIGKILL every live descendant of root, all levels at once, again until none is left (a process can fork between
 * the table and the signal; the shim, their subreaper, inherits the orphans of the ones that die first), then root
 * itself when include_root -- stopped first, so it neither forks nor, a shim, writes an exit file while its tree
 * dies (a terminated job object leaves none); the number of processes signalled. -1 when root is not running */
static int kill_tree(uint32_t root, uint64_t root_start, bool include_root)
{
    if (!running(root, root_start)) return -1;
    if (include_root) kill((pid_t)root, SIGSTOP);
    std::set<uint32_t> signalled;
    for (int round = 0; round < 50 && running(root, root_start); round++) {
        Snapshot s;
        take_snapshot(s);
        std::vector<uint32_t> live;
        for (uint32_t pid : descendants(s, root))
            if (!dead_state(s.procs[s.index.at(pid)].state)) live.push_back(pid);
        if (live.empty()) break;
        for (size_t i = live.size(); i-- > 0;)
            if (kill((pid_t)live[i], SIGKILL) == 0) signalled.insert(live[i]);
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    int n = (int)signalled.size();
    if (include_root && running(root, root_start) && kill((pid_t)root, SIGKILL) == 0) n++;
    return n;
}

/* ---- jobs --------------------------------------------------------------------------- */

struct PosixJob {
    uint32_t pid = 0;                /* the shim */
    uint64_t start = 0, key = 0, cap = 0, peak = 0;
    std::string file, log, exit_path;
    double cpu_s = 0;
    int over = 0;                    /* polls in a row over the cap */
    bool cap_hit = false, ended = false;
};

static std::mutex g_events_mu;
static std::deque<std::pair<uint64_t, ProcEvent>> g_events;

static void post_event(uint64_t key, ProcEvent ev)
{
    std::lock_guard<std::mutex> g(g_events_mu);
    g_events.push_back({key, ev});
}

bool proc_next_event(uint64_t &key, ProcEvent &ev)
{
    std::lock_guard<std::mutex> g(g_events_mu);
    if (g_events.empty()) return false;
    key = g_events.front().first;
    ev = g_events.front().second;
    g_events.pop_front();
    return true;
}

static bool write_job_file(const PosixJob &j, std::string &err)
{
    Json o = Json::object();
    o.set("pid", Json::number(j.pid));
    o.set("start", Json::string(std::to_string(j.start)));
    o.set("boot", Json::string(boot_id()));
    o.set("cap", Json::string(std::to_string(j.cap)));
    o.set("key", Json::string(std::to_string(j.key)));
    o.set("log", Json::string(j.log));
    o.set("exit", Json::string(j.exit_path));
    return store_write_atomic(j.file, o.dump(true) + "\n", err);
}

static bool read_job_file(const std::string &path, PosixJob &j, std::string &boot)
{
    std::string text;
    Json o;
    if (path.empty() || !store_read(path, text) || json_parse(text, o) || o.type != Json::Object) return false;
    j = PosixJob();
    j.file = path;
    j.pid = (uint32_t)o.i64("pid");
    j.start = std::strtoull(o.str("start").c_str(), nullptr, 10);
    j.cap = std::strtoull(o.str("cap").c_str(), nullptr, 10);
    j.key = std::strtoull(o.str("key").c_str(), nullptr, 10);
    j.log = o.str("log");
    j.exit_path = o.str("exit");
    boot = o.str("boot");
    return j.pid != 0;
}

/* the inherited environment with overrides, "K=V" */
static std::vector<std::string> env_list(const std::vector<std::pair<std::string, std::string>> &env)
{
    std::map<std::string, std::string> vars;
    for (char **e = environ; e && *e; e++) {
        const char *eq = std::strchr(*e, '=');
        if (eq && eq != *e) vars[std::string(*e, (size_t)(eq - *e))] = eq + 1;
    }
    for (const auto &kv : env) vars[kv.first] = kv.second;
    std::vector<std::string> out;
    for (const auto &kv : vars) out.push_back(kv.first + "=" + kv.second);
    return out;
}

static std::vector<char *> c_array(const std::vector<std::string> &v)
{
    std::vector<char *> out;
    for (const std::string &s : v) out.push_back(const_cast<char *>(s.c_str()));
    out.push_back(nullptr);
    return out;
}

/* a descriptor at 3 or above (the child puts 0..2 in place with dup2; one of ours sitting there would be overwritten) */
static int fd_above2(int fd)
{
    if (fd < 0 || fd > 2) return fd;
    int d = fcntl(fd, F_DUPFD_CLOEXEC, 3);
    close(fd);
    return d;
}

/* every descriptor from 3 up closed, but keep */
static void close_from_3(int keep, int max_fd)
{
#if defined(__linux__) && defined(SYS_close_range)
    if ((keep <= 3 || syscall(SYS_close_range, 3u, (unsigned)(keep - 1), 0u) == 0) && syscall(SYS_close_range, (unsigned)(keep + 1), ~0u, 0u) == 0)
        return;
#endif
    for (int fd = 3; fd < max_fd; fd++)
        if (fd != keep) close(fd);
}

struct LaunchMsg { char tag; int32_t value; int32_t err; };    /* 'P' the shim's pid; 'C' chdir / 'X' exec failed, errno */

static void report(int fd, char tag, int32_t value, int32_t err)
{
    LaunchMsg m;
    std::memset(&m, 0, sizeof m);
    m.tag = tag;
    m.value = value;
    m.err = err;
    ssize_t w = write(fd, &m, sizeof m);
    (void)w;
}

int proc_launch(const ProcSpec &spec, ProcHandle &h, std::string &err)
{
    h = ProcHandle();
    if (spec.argv.empty()) { err = "empty argv"; return -1; }
    if (spec.job_name.empty()) { err = "no job file"; return -1; }
    {   /* a live shim behind the job file: the job "already exists" (a job object of that name, on Windows) */
        ProcHandle again;
        if (proc_adopt(spec.job_name, 0, again) == 0) {
            proc_close(again);
            err = "job " + spec.job_name + " already exists";
            return -1;
        }
    }
    /* everything the child needs, made before the fork: after it, the child calls only async-signal-safe functions */
    std::vector<std::string> args{sys_self_exe(), "shim", spec.exit_path};
    args.insert(args.end(), spec.argv.begin(), spec.argv.end());
    std::vector<char *> argv = c_array(args);
    std::vector<std::string> envs = env_list(spec.env);
    std::vector<char *> envp = c_array(envs);
    const char *cwd = spec.cwd.empty() ? nullptr : spec.cwd.c_str();
    long open_max = sysconf(_SC_OPEN_MAX);
    int max_fd = (int)std::min(65536L, open_max > 0 ? open_max : 1024L);
    int log = fd_above2(open(spec.log_path.c_str(), O_WRONLY | O_APPEND | O_CREAT | O_CLOEXEC, 0644));
    if (log < 0) { err = "cannot open log " + spec.log_path + " (" + std::strerror(errno) + ")"; return -1; }
    int nul = fd_above2(open("/dev/null", O_RDONLY | O_CLOEXEC));
    int pfd[2] = {-1, -1};
    if (nul < 0 || pipe2(pfd, O_CLOEXEC) != 0) {
        err = std::string("cannot prepare the launch (") + std::strerror(errno) + ")";
        close(log);
        if (nul >= 0) close(nul);
        return -1;
    }
    pfd[0] = fd_above2(pfd[0]);
    pfd[1] = fd_above2(pfd[1]);
    pid_t mid = fork();
    if (mid < 0) {
        err = std::string("fork failed (") + std::strerror(errno) + ")";
        close(log); close(nul); close(pfd[0]); close(pfd[1]);
        return -1;
    }
    if (mid == 0) {
        /* the intermediate: start the shim, say its pid, leave -- the shim is then init's (or a subreaper's), never
         * the orchestrator's */
        pid_t shim = fork();
        if (shim == 0) {
            setsid();
            dup2(nul, 0);
            dup2(log, 1);
            dup2(log, 2);
            close_from_3(pfd[1], max_fd);
            if (cwd && chdir(cwd) != 0) { report(pfd[1], 'C', 0, errno); _exit(127); }
            int now = getpriority(PRIO_PROCESS, 0);
            if (now < 10) setpriority(PRIO_PROCESS, 0, 10);
            sigset_t none;
            sigemptyset(&none);
            sigprocmask(SIG_SETMASK, &none, nullptr);
            for (int sig = 1; sig < 32; sig++)
                if (sig != SIGKILL && sig != SIGSTOP) signal(sig, SIG_DFL);
            execve("/proc/self/exe", argv.data(), envp.data());   /* this engine, even when its file was replaced */
            report(pfd[1], 'X', 0, errno);
            _exit(127);
        }
        report(pfd[1], 'P', (int32_t)shim, shim < 0 ? errno : 0);
        _exit(0);
    }
    close(pfd[1]);
    close(log);
    close(nul);
    int status = 0;
    while (waitpid(mid, &status, 0) < 0 && errno == EINTR) {}
    pid_t shim = -1;
    char failed = 0;
    int fail_errno = 0;
    for (;;) {
        LaunchMsg m;
        ssize_t n = read(pfd[0], &m, sizeof m);
        if (n < 0 && errno == EINTR) continue;
        if (n != (ssize_t)sizeof m) break;                /* EOF: the shim is running (its copy closed on exec) */
        if (m.tag == 'P') {
            shim = m.value;
            if (shim < 0) { failed = 'F'; fail_errno = m.err; }
        } else {
            failed = m.tag;
            fail_errno = m.err;
        }
    }
    close(pfd[0]);
    if (failed || shim <= 0) {
        const char *what = failed == 'C' ? "cannot enter the working directory " : failed == 'X' ? "cannot start the shim " : "fork failed ";
        err = std::string(what) + (failed == 'C' ? spec.cwd : failed == 'X' ? args[0] : std::string()) + " (" + std::strerror(fail_errno) + ")";
        return -1;
    }
    auto *j = new PosixJob;
    j->pid = (uint32_t)shim;
    j->key = spec.completion_key;
    j->cap = spec.mem_cap;
    j->file = spec.job_name;
    j->log = spec.log_path;
    j->exit_path = spec.exit_path;
    PInfo p;
    if (read_stat(j->pid, p)) j->start = p.start;        /* a zombie still has its start time: only a reaped one has none */
    std::string werr;
    if (!write_job_file(*j, werr))                         /* not fatal: a restart then follows the job through its shim */
        std::fprintf(stderr, "[orchestrator] cannot write the job file %s (%s)\n", j->file.c_str(), werr.c_str());
    h.job = j;
    h.pid = j->pid;
    h.created = token(j->start);
    return 0;
}

/* a line in the job's log, written off the caller's thread (the scheduler polls without touching a disk) */
static void note_in_log(const std::string &log, const std::string &line)
{
    if (log.empty()) return;
    std::thread([log, line] {
        std::string err;
        store_append(log, line + "\n", err);
    }).detach();
}

int proc_poll(const ProcHandle &h, ProcStatus &st)
{
    st = ProcStatus();
    PosixJob *j = (PosixJob *)h.job;
    if (!j) return -1;
    PInfo shim;
    bool ours = read_stat(j->pid, shim) && shim.start == j->start;
    if (ours && dead_state(shim.state)) {
        int status = 0;
        waitpid((pid_t)j->pid, &status, WNOHANG);         /* a shim that came back to us (as init's heir) is ours to reap */
        ours = false;
    }
    if (!ours) {
        if (!j->ended) { j->ended = true; post_event(j->key, PROC_EVENT_EMPTY); }
        st.mem_peak = j->peak;
        st.cpu_seconds = j->cpu_s;
        return 0;
    }
    std::shared_ptr<const Snapshot> s = snapshot(0.25);
    auto in = s->index.find(j->pid);
    if (in == s->index.end() || s->procs[in->second].start != j->start) s = snapshot(0);   /* younger than the table */
    TreeUse u = tree_use(*s, shim);
    j->peak = std::max(j->peak, u.mem);
    j->cpu_s = std::max(j->cpu_s, (double)u.cpu_ticks / (double)clock_ticks());
    st.alive = true;
    st.processes = u.processes;
    st.mem_now = u.mem;
    st.mem_peak = j->peak;
    st.cpu_seconds = j->cpu_s;
    if (j->cap && u.mem > j->cap) {
        if (++j->over >= 2) {
            char line[256];
            std::snprintf(line, sizeof line, "[orchestrator] memory cap exceeded: the job uses %.2f GB, its cap is %.2f GB; its processes are killed",
                          (double)u.mem / 1073741824.0, (double)j->cap / 1073741824.0);
            note_in_log(j->log, std::string(line) + " (" + now_iso() + ")");
            kill_tree(j->pid, j->start, false);
            if (!j->cap_hit) { j->cap_hit = true; post_event(j->key, PROC_EVENT_MEMORY_LIMIT); }
            j->over = 0;
        }
    } else {
        j->over = 0;
    }
    return 0;
}

int proc_kill(const ProcHandle &h, uint32_t code)
{
    (void)code;                     /* a signal carries no exit code: the job ends with none, as a terminated job object */
    PosixJob *j = (PosixJob *)h.job;
    if (!j) return -1;
    return kill_tree(j->pid, j->start, true) >= 0 ? 0 : -1;
}

int proc_set_mem_limit(const ProcHandle &h, uint64_t bytes, std::string &err)
{
    PosixJob *j = (PosixJob *)h.job;
    if (!j) { err = "the job is not open"; return -1; }
    if (!bytes) { err = "a cap of 0 bytes"; return -1; }
    uint64_t was = j->cap;
    j->cap = bytes;
    if (!write_job_file(*j, err)) { j->cap = was; return -1; }
    j->over = 0;
    return 0;
}

int proc_mem_limit(const ProcHandle &h, uint64_t &bytes)
{
    bytes = 0;
    PosixJob *j = (PosixJob *)h.job;
    if (!j) return -1;
    bytes = j->cap;
    return 0;
}

int proc_adopt(const std::string &job_name, uint64_t completion_key, ProcHandle &h)
{
    h = ProcHandle();
    PosixJob j;
    std::string boot;
    if (!read_job_file(job_name, j, boot) || boot != boot_id() || !running(j.pid, j.start)) return -1;
    if (completion_key) j.key = completion_key;
    auto *pj = new PosixJob(j);
    h.job = pj;
    h.pid = pj->pid;
    h.created = token(pj->start);
    return 0;
}

void proc_close(ProcHandle &h)
{
    delete (PosixJob *)h.job;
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

/* ---- no CPU envelope ------------------------------------------------------------------- */

int proc_envelope_open(const std::string &name, std::string &err)
{
    (void)name;
    err = "no CPU envelope on this OS (a Windows job object)";
    return -1;
}

int proc_envelope_set_threads(double threads, int cores, std::string &err)
{
    (void)threads;
    (void)cores;
    err = "the CPU envelope is not open";
    return -1;
}

double proc_envelope_threads(int cores) { (void)cores; return -1; }
bool proc_envelope_is_open() { return false; }
int proc_in_envelope(const ProcHandle &h) { (void)h; return 0; }
void proc_envelope_close() {}

ProcCaps proc_caps()
{
    return ProcCaps();
}

/* ---- processes it did not start ----------------------------------------------------------- */

struct External { uint32_t pid = 0; uint64_t start = 0; bool reaped = false; uint32_t code = 0; };

static uint32_t decode_status(int status)
{
    if (WIFEXITED(status)) return (uint32_t)WEXITSTATUS(status);
    if (WIFSIGNALED(status)) return 128u + (uint32_t)WTERMSIG(status);
    return PROC_EXIT_UNKNOWN;
}

int proc_external_open(uint32_t pid, uint64_t expect_created, void *&handle, uint64_t &created)
{
    handle = nullptr;
    created = 0;
    PInfo p;
    if (!pid || !read_stat(pid, p)) return -1;
    uint64_t t = token(p.start);
    if (expect_created && t != expect_created) return -1;
    auto *e = new External;
    e->pid = pid;
    e->start = p.start;
    handle = e;
    created = t;
    return 0;
}

int proc_external_poll(void *handle, bool &alive, uint32_t &exit_code)
{
    alive = false;
    exit_code = 0;
    External *e = (External *)handle;
    if (!e) return -1;
    if (!e->reaped) {
        int status = 0;
        pid_t r = waitpid((pid_t)e->pid, &status, WNOHANG);  /* our own child (the selftests'): its real exit code */
        if (r == (pid_t)e->pid) { e->reaped = true; e->code = decode_status(status); }
    }
    if (e->reaped) { exit_code = e->code; return 0; }
    if (running(e->pid, e->start)) { alive = true; return 0; }
    exit_code = PROC_EXIT_UNKNOWN;                         /* a stranger's exit code goes to its parent alone */
    return 0;
}

void proc_external_close(void *&handle)
{
    delete (External *)handle;
    handle = nullptr;
}

int proc_table(ProcTable &t)
{
    t.pid_parent.clear();
    t.names.clear();
    Snapshot s;
    take_snapshot(s);
    if (s.procs.empty()) return -1;
    for (const PInfo &p : s.procs) {
        t.pid_parent.push_back({p.pid, p.ppid});
        t.names.push_back(p.name);
    }
    return 0;
}

/* root and its descendants in a ProcTable, root first */
static std::vector<uint32_t> table_tree(const ProcTable &t, uint32_t root)
{
    std::vector<uint32_t> out{root};
    std::set<uint32_t> seen{root};
    for (size_t i = 0; i < out.size(); i++)
        for (const auto &pp : t.pid_parent)
            if (pp.second == out[i] && pp.first != out[i] && seen.insert(pp.first).second) out.push_back(pp.first);
    return out;
}

uint64_t proc_tree_private(const ProcTable &t, uint32_t root)
{
    uint64_t total = 0;
    PInfo r;
    if (!root || !read_stat(root, r)) return 0;
    for (uint32_t pid : table_tree(t, root)) total += private_bytes(pid);
    return total;
}

uint32_t proc_ancestor_in(const ProcTable &t, uint32_t pid, const std::vector<uint32_t> &roots)
{
    uint32_t cur = pid;
    for (int depth = 0; cur && depth < 64; depth++) {
        if (std::find(roots.begin(), roots.end(), cur) != roots.end()) return cur;
        uint32_t parent = 0;
        for (const auto &pp : t.pid_parent) if (pp.first == cur) { parent = pp.second; break; }
        if (!parent || parent == cur) return 0;
        cur = parent;
    }
    return 0;
}

int proc_kill_tree(uint32_t root, uint32_t code)
{
    (void)code;
    PInfo r;
    if (!root || !read_stat(root, r)) return 0;
    return std::max(0, kill_tree(root, r.start, true));
}

int proc_kill_tree_checked(uint32_t root, uint64_t expect_created, uint32_t code)
{
    (void)code;
    PInfo r;
    if (!root || !expect_created || !read_stat(root, r) || token(r.start) != expect_created) return -1;
    return kill_tree(root, r.start, true);
}

std::vector<std::pair<uint32_t, std::string>> proc_tree_names(uint32_t root, uint64_t expect_created)
{
    std::vector<std::pair<uint32_t, std::string>> out;
    PInfo r;
    if (!root || !read_stat(root, r) || (expect_created && token(r.start) != expect_created)) return out;
    Snapshot s;
    take_snapshot(s);
    out.push_back({root, r.name});
    for (uint32_t pid : descendants(s, root)) out.push_back({pid, s.procs[s.index.at(pid)].name});
    return out;
}

int proc_job_pids(const ProcHandle &h, std::vector<uint32_t> &pids)
{
    pids.clear();
    PInfo r;
    if (!h.pid || !read_stat(h.pid, r)) return -1;
    Snapshot s;
    take_snapshot(s);
    pids.push_back(h.pid);
    for (uint32_t pid : descendants(s, h.pid)) pids.push_back(pid);
    return 0;
}

std::vector<uint32_t> proc_tree_pids(const ProcTable &t, uint32_t root)
{
    PInfo r;
    if (!root || !read_stat(root, r)) return {};
    return table_tree(t, root);
}

/* the cards' live load (2026-10-16) is read through NVML on Windows (orch_proc.cpp); here a dlopen of libnvidia-ml.so.1
 * would do the same -- not wired yet, so the status says so and admission never depends on it */
int gpu_load(const std::string &uuid, int index, GpuLoad &out)
{
    (void)uuid;
    (void)index;
    out = GpuLoad();
    out.error = "the cards' live load is read through NVML on Windows only (orch_proc.cpp); not wired on this platform yet";
    return -1;
}

/* a process's arguments (/proc/<pid>/cmdline) */
static std::vector<std::string> cmdline_of(uint32_t pid)
{
    std::vector<std::string> out;
    char path[64];
    std::snprintf(path, sizeof path, "/proc/%u/cmdline", pid);
    std::string text;
    if (!store_read(path, text)) return out;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t nul = text.find('\0', pos);
        if (nul == std::string::npos) nul = text.size();
        out.push_back(text.substr(pos, nul - pos));
        pos = nul + 1;
    }
    return out;
}

int proc_find_shim(const std::string &exit_path, uint32_t &pid)
{
    pid = 0;
    DIR *d = opendir("/proc");
    if (!d) return -1;
    int rc = -1;
    while (struct dirent *e = readdir(d)) {
        char *end = nullptr;
        unsigned long p = std::strtoul(e->d_name, &end, 10);
        if (!p || !end || *end) continue;
        std::vector<std::string> a = cmdline_of((uint32_t)p);
        if (a.size() < 4 || a[1] != "shim" || a[2] != exit_path) continue;
        size_t slash = a[0].find_last_of('/');
        std::string base = slash == std::string::npos ? a[0] : a[0].substr(slash + 1);
        if (base.compare(0, 12, "orchestrator") != 0) continue;
        PInfo info;
        if (!read_stat((uint32_t)p, info) || dead_state(info.state)) continue;
        pid = (uint32_t)p;
        rc = 0;
        break;
    }
    closedir(d);
    return rc;
}

/* ---- the shim ------------------------------------------------------------------------- */

/* the CPU seconds of the shim and of every process of the job it has reaped (each parent's count holds the ones it
 * reaped): what a job object counts for processes that have ended */
static double job_cpu_seconds()
{
    struct rusage self, kids;
    if (getrusage(RUSAGE_SELF, &self) != 0 || getrusage(RUSAGE_CHILDREN, &kids) != 0) return -1;
    auto s = [](const struct timeval &t) { return (double)t.tv_sec + (double)t.tv_usec * 1e-6; };
    return s(self.ru_utime) + s(self.ru_stime) + s(kids.ru_utime) + s(kids.ru_stime);
}

static void write_exit(const std::string &exit_path, uint32_t code, const std::string &note, const std::string &ended = std::string(),
                       double cpu_s = -1)
{
    std::string text = "{\"exit_code\":" + std::to_string(code) + ",\"ended\":\"" + (ended.empty() ? now_iso() : ended) + "\",\"note\":\"" +
                       json_escape(note) + "\"";
    if (cpu_s >= 0) {
        char buf[64];
        std::snprintf(buf, sizeof buf, ",\"cpu_s\":%.3f", cpu_s);
        text += buf;
    }
    text += "}\n";
    /* flushed before the rename: a power cut right after the job ends cannot leave a zero-filled exit file, which
     * would turn a finished job into a lost one */
    std::string err;
    for (int k = 0; k < 5 && !store_write_atomic(exit_path, text, err); k++) sys_sleep(0.2 * (k + 1));
}

static volatile sig_atomic_t g_command_pid = 0;

/* a signal the shim receives goes on to the command (the shim itself stays to record how the command ended) */
static void forward_signal(int sig)
{
    pid_t p = (pid_t)g_command_pid;
    if (p > 0) kill(p, sig);
}

int proc_shim_main(const std::vector<std::string> &args)
{
    if (args.size() < 3) return 64;
    const std::string &exit_path = args[1];
#ifdef __linux__
    prctl(PR_SET_CHILD_SUBREAPER, 1L, 0L, 0L, 0L);        /* the job's orphans come back here: it is the whole job */
#endif
    std::vector<std::string> cmd(args.begin() + 2, args.end());
    std::vector<char *> argv = c_array(cmd);
    int pfd[2] = {-1, -1};
    if (pipe2(pfd, O_CLOEXEC) != 0) {
        std::fprintf(stderr, "[orchestrator shim] cannot start the command (pipe: %s)\n", std::strerror(errno));
        write_exit(exit_path, 127, "command did not start");
        return 127;
    }
    pid_t child = fork();
    if (child == 0) {
        close(pfd[0]);
        execvp(argv[0], argv.data());
        int e = errno;
        ssize_t w = write(pfd[1], &e, sizeof e);
        (void)w;
        _exit(127);
    }
    close(pfd[1]);
    if (child < 0) {
        std::fprintf(stderr, "[orchestrator shim] cannot start the command (fork: %s)\n", std::strerror(errno));
        close(pfd[0]);
        write_exit(exit_path, 127, "command did not start");
        return 127;
    }
    g_command_pid = child;
    struct sigaction sa;
    std::memset(&sa, 0, sizeof sa);
    sa.sa_handler = forward_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESTART;
    for (int sig : {SIGTERM, SIGINT, SIGHUP, SIGQUIT, SIGUSR1, SIGUSR2}) sigaction(sig, &sa, nullptr);
    int exec_errno = 0;
    for (;;) {
        ssize_t n = read(pfd[0], &exec_errno, sizeof exec_errno);
        if (n < 0 && errno == EINTR) continue;
        if (n != (ssize_t)sizeof exec_errno) exec_errno = 0;
        break;
    }
    close(pfd[0]);
    int status = 0;
    while (waitpid(child, &status, 0) < 0 && errno == EINTR) {}
    g_command_pid = 0;
    uint32_t code = 0;
    std::string note;
    if (exec_errno) {
        std::fprintf(stderr, "[orchestrator shim] cannot start the command: %s: %s\n", cmd[0].c_str(), std::strerror(exec_errno));
        std::fflush(stderr);
        code = 127;
        note = "command did not start";
    } else if (WIFSIGNALED(status)) {
        code = 128u + (uint32_t)WTERMSIG(status);
        note = "killed by signal " + std::to_string(WTERMSIG(status));
    } else {
        code = (uint32_t)WEXITSTATUS(status);
        note = "exited";
    }
    std::string ended = now_iso();
    write_exit(exit_path, code, note, ended, job_cpu_seconds());
    /* the job lasts while anything it started runs: the shim reaps them all, then ends -- and counts their CPU too */
    bool more = false;
    for (;;) {
        pid_t r = waitpid(-1, &status, 0);
        if (r < 0 && errno == EINTR) continue;
        if (r < 0) break;
        more = true;
    }
    if (more) write_exit(exit_path, code, note, ended, job_cpu_seconds());
    return (int)code;
}

/* ---- the machine ---------------------------------------------------------------------- */

int sys_mem(SysMem &m)
{
    char buf[8192];
    size_t n = 0;
    if (!read_small("/proc/meminfo", buf, sizeof buf, n)) return -1;
    auto kb = [&](const char *key) -> uint64_t {
        const char *at = std::strstr(buf, key);
        return at ? std::strtoull(at + std::strlen(key), nullptr, 10) * 1024 : 0;
    };
    uint64_t total = kb("MemTotal:"), avail = kb("MemAvailable:"), swap_total = kb("SwapTotal:"), swap_free = kb("SwapFree:");
    if (!total) return -1;
    m.phys_total = total;
    m.phys_free = avail;
    /* what jobs can still be given: memory and swap, as Windows' commit limit counts RAM and the page file */
    m.commit_total = total + swap_total;
    m.commit_free = avail + swap_free;
    return 0;
}

int sys_cores()
{
#ifdef __linux__
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) == 0) {
        int n = CPU_COUNT(&set);
        if (n > 0) return n;
    }
#endif
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (int)n : 1;
}

double sys_boot_epoch()
{
    struct timespec up;
#ifdef CLOCK_BOOTTIME
    if (clock_gettime(CLOCK_BOOTTIME, &up) != 0)          /* runs through suspend, like GetTickCount64 */
#endif
        clock_gettime(CLOCK_MONOTONIC, &up);
    return (double)time(nullptr) - (double)up.tv_sec - (double)up.tv_nsec * 1e-9;
}

std::string now_iso()
{
    time_t t = time(nullptr);
    struct tm g;
    gmtime_r(&t, &g);
    char buf[32];
    strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%SZ", &g);
    return buf;
}

double now_seconds()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

/* ---- plain children (the selftests') -------------------------------------------------- */

struct Child { pid_t pid = 0; bool reaped = false; uint32_t code = 0; };

int proc_child_start(const std::vector<std::string> &argv, const std::string &out_path, ProcChild &c)
{
    c = ProcChild();
    if (argv.empty()) return -1;
    std::vector<char *> a = c_array(argv);
    int out = out_path.empty() ? -1 : fd_above2(open(out_path.c_str(), O_WRONLY | O_APPEND | O_CREAT | O_CLOEXEC, 0644));
    if (!out_path.empty() && out < 0) return -1;
    int nul = fd_above2(open("/dev/null", O_RDONLY | O_CLOEXEC));
    pid_t pid = fork();
    if (pid == 0) {
        if (nul >= 0) dup2(nul, 0);
        if (out >= 0) { dup2(out, 1); dup2(out, 2); }
        execv(a[0], a.data());
        _exit(127);
    }
    if (out >= 0) close(out);
    if (nul >= 0) close(nul);
    if (pid < 0) return -1;
    auto *ch = new Child;
    ch->pid = pid;
    c.handle = ch;
    c.pid = (uint32_t)pid;
    return 0;
}

/* reaps it when it has ended; true then (an ECHILD: someone else reaped it -- it has ended too) */
static bool child_ended(Child *ch)
{
    if (ch->reaped) return true;
    int status = 0;
    pid_t r = waitpid(ch->pid, &status, WNOHANG);
    if (r == ch->pid) { ch->reaped = true; ch->code = decode_status(status); return true; }
    if (r < 0 && errno == ECHILD) { ch->reaped = true; ch->code = PROC_EXIT_UNKNOWN; return true; }
    return false;
}

bool proc_child_wait(ProcChild &c, double seconds, uint32_t *code)
{
    Child *ch = (Child *)c.handle;
    if (!ch) return false;
    double end = now_seconds() + seconds;
    for (;;) {
        if (child_ended(ch)) { if (code) *code = ch->code; return true; }
        if (now_seconds() >= end) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

void proc_child_kill(ProcChild &c)
{
    Child *ch = (Child *)c.handle;
    if (ch && !child_ended(ch)) kill(ch->pid, SIGKILL);
}

void proc_child_close(ProcChild &c)
{
    Child *ch = (Child *)c.handle;
    if (ch && !child_ended(ch)) {
        /* still running: let it go, and keep it from becoming a zombie of ours when it ends */
        std::thread([pid = ch->pid] { int status = 0; while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {} }).detach();
    }
    delete ch;
    c = ProcChild();
}

/* ---- selftest ------------------------------------------------------------------------- */

static std::string read_all(const std::string &path)
{
    std::string text;
    store_read(path, text);
    return text;
}

static bool wait_done(const ProcHandle &h, double seconds)
{
    double end = now_seconds() + seconds;
    while (now_seconds() < end) {
        ProcStatus st;
        if (proc_poll(h, st) == 0 && !st.alive) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return false;
}

int proc_selftest(const std::string &self_exe)
{
    int fails = 0;
    std::string dir = sys_temp_dir() + "orch_selftest_" + std::to_string(sys_pid());
    sys_make_dirs(dir);
    auto spec_for = [&](const char *name, std::vector<std::string> argv, uint64_t cap, uint64_t key) {
        ProcSpec spec;
        spec.argv = argv;
        spec.log_path = path_join(dir, std::string(name) + ".log");
        spec.exit_path = path_join(dir, std::string(name) + ".exit.json");
        spec.job_name = path_join(dir, std::string(name) + ".job");
        spec.mem_cap = cap;
        spec.completion_key = key;
        spec.env.push_back({"ORCH_SELFTEST_VALUE", "hello world"});
        return spec;
    };
    struct Case { const char *name; std::vector<std::string> argv; uint64_t cap; int expect_exit; const char *expect_log; };
    Case cases[] = {
        {"exit", {self_exe, "testchild", "exit", "7"}, 0, 7, "testchild exit 7"},
        {"env", {self_exe, "testchild", "env", "ORCH_SELFTEST_VALUE"}, 0, 0, "ORCH_SELFTEST_VALUE=hello world"},
        /* the polled cap: 400 MB held against 96 MB -- the command is killed (128 + SIGKILL), the log says why */
        {"cap", {self_exe, "testchild", "hold", "400", "20"}, (uint64_t)96 << 20, 128 + SIGKILL, "memory cap exceeded"},
        {"nostart", {path_join(dir, "no_such_program")}, 0, 127, "cannot start the command"},
    };
    uint64_t key = 0xA000;
    for (const Case &c : cases) {
        ProcSpec spec = spec_for(c.name, c.argv, c.cap, ++key);
        ProcHandle h;
        std::string err;
        if (proc_launch(spec, h, err)) { std::fprintf(stderr, "  orch_proc %s: launch failed: %s\n", c.name, err.c_str()); fails++; continue; }
        bool done = wait_done(h, 30);
        uint32_t code = 0xFFFFFFFF;
        double cpu_s = -1;
        bool exited = proc_read_exit(spec.exit_path, code, &cpu_s) == 0;
        std::string log = read_all(spec.log_path);
        for (int k = 0; k < 50 && log.find(c.expect_log) == std::string::npos; k++) { sys_sleep(0.02); log = read_all(spec.log_path); }
        bool bad = !done || !exited || (int)code != c.expect_exit || log.find(c.expect_log) == std::string::npos || !(cpu_s >= 0);
        if (bad) std::fprintf(stderr, "  orch_proc %s: done %d exited %d code %u cpu_s %.3f log '%s'\n", c.name, done, exited, code, cpu_s, log.c_str());
        fails += bad;
        proc_close(h);
    }
    {   /* a launch into a working directory that does not exist fails at once, with the reason */
        ProcSpec spec = spec_for("nocwd", {self_exe, "testchild", "exit", "0"}, 0, ++key);
        spec.cwd = path_join(dir, "no_such_dir");
        ProcHandle h;
        std::string err;
        bool refused = proc_launch(spec, h, err) != 0 && err.find("working directory") != std::string::npos;
        if (!refused) { std::fprintf(stderr, "  orch_proc nocwd: launched (%s)\n", err.c_str()); fails++; proc_close(h); }
    }
    /* the events: the cap posted a memory limit, every job its end */
    int empties = 0, limits = 0;
    uint64_t k = 0;
    ProcEvent ev;
    while (proc_next_event(k, ev)) { if (ev == PROC_EVENT_EMPTY) empties++; if (ev == PROC_EVENT_MEMORY_LIMIT) limits++; }
    if (empties < 4 || limits < 1) { std::fprintf(stderr, "  orch_proc events: %d ended, %d memory limits\n", empties, limits); fails++; }
    {   /* a job outlives its command while anything it started runs (the shim is their subreaper); the exit file is
         * written when the command ends; a restarted orchestrator re-opens the job by its file and finds the shim
         * by its exit path; kill ends every process and leaves no exit file */
        ProcSpec spec = spec_for("orphan", {self_exe, "testchild", "spawn", "60"}, 0, ++key);
        ProcHandle h;
        std::string err;
        if (proc_launch(spec, h, err)) { std::fprintf(stderr, "  orch_proc orphan: launch failed: %s\n", err.c_str()); fails++; }
        else {
            uint32_t code = 0xFFFFFFFF;
            double end = now_seconds() + 10;
            while (proc_read_exit(spec.exit_path, code) != 0 && now_seconds() < end) sys_sleep(0.05);
            sys_sleep(0.3);                                /* the process table a poll reads may be 0.25 s old */
            ProcStatus st;
            proc_poll(h, st);
            bool outlives = code == 0 && st.alive && st.processes >= 2;
            ProcHandle again;
            bool adopt = proc_adopt(spec.job_name, 0, again) == 0 && again.pid == h.pid && again.created == h.created;
            uint32_t shim = 0;
            bool found = proc_find_shim(spec.exit_path, shim) == 0 && shim == h.pid;
            uint64_t created = 0;
            void *ext = nullptr;
            bool same = proc_external_open(h.pid, h.created, ext, created) == 0 && created == h.created;
            proc_external_close(ext);
            ProcHandle dup;
            bool exists = proc_launch(spec, dup, err) != 0 && err.find("already exists") != std::string::npos;
            if (!exists) { proc_kill(dup, 1); proc_close(dup); }
            proc_kill(again, 1);
            bool gone = wait_done(h, 10);
            proc_close(again);
            ProcHandle after;
            bool stale = proc_adopt(spec.job_name, 0, after) != 0;
            if (!outlives || !adopt || !found || !same || !exists || !gone || !stale)
                std::fprintf(stderr, "  orch_proc orphan: exit %u alive %d processes %u adopt %d found %d (shim %u, pid %u) same %d exists %d gone %d stale %d\n",
                             code, st.alive, st.processes, adopt, found, shim, h.pid, same, exists, gone, stale);
            fails += !outlives || !adopt || !found || !same || !exists || !gone || !stale;
            proc_close(h);
        }
    }
    {   /* kill: a sleeping child dies with the job; a cap moved on a running job is kept in its job file */
        ProcSpec spec = spec_for("kill", {self_exe, "testchild", "sleep", "60"}, 0, ++key);
        ProcHandle h;
        std::string err;
        if (proc_launch(spec, h, err)) fails++;
        else {
            sys_sleep(0.3);
            ProcStatus st;
            bool alive = proc_poll(h, st) == 0 && st.alive && st.processes >= 2;   /* the shim and the child */
            bool capped = proc_set_mem_limit(h, (uint64_t)2 << 30, err) == 0;
            ProcHandle again;
            uint64_t cap = 0;
            bool adopt = proc_adopt(spec.job_name, 0, again) == 0 && proc_mem_limit(again, cap) == 0 && cap == ((uint64_t)2 << 30);
            proc_close(again);
            proc_kill(h, 15);
            bool gone = wait_done(h, 10);
            uint32_t code = 0;
            bool no_exit = proc_read_exit(spec.exit_path, code) != 0;
            if (!alive || !capped || !adopt || !gone || !no_exit)
                std::fprintf(stderr, "  orch_proc kill: alive %d capped %d adopt %d gone %d no_exit %d\n", alive, capped, adopt, gone, no_exit);
            fails += !alive || !capped || !adopt || !gone || !no_exit;
            proc_close(h);
        }
    }
    {   /* a process it did not start: its tree, its kill, and -- our own child -- its exit code */
        ProcChild c;
        if (proc_child_start({self_exe, "testchild", "sleep", "60"}, "", c)) fails++;
        else {
            sys_sleep(0.2);
            void *ext = nullptr;
            uint64_t created = 0;
            bool open = proc_external_open(c.pid, 0, ext, created) == 0;
            bool alive = false;
            uint32_t code = 0;
            bool polled = open && proc_external_poll(ext, alive, code) == 0 && alive;
            std::vector<std::pair<uint32_t, std::string>> names = proc_tree_names(c.pid, created);
            bool named = !names.empty() && names[0].first == c.pid;
            int n = proc_kill_tree_checked(c.pid, created, 1);
            uint32_t got = 0;
            bool ended = proc_child_wait(c, 10, &got) && got == 128 + SIGKILL;
            proc_external_poll(ext, alive, code);
            if (!open || !polled || !named || n != 1 || !ended || alive)
                std::fprintf(stderr, "  orch_proc external: open %d polled %d named %d killed %d ended %d (code %u) alive %d\n", open, polled, named, n, ended, got, alive);
            fails += !open || !polled || !named || n != 1 || !ended || alive;
            proc_external_close(ext);
            proc_child_close(c);
        }
    }
    ProcHandle none;
    fails += proc_adopt(path_join(dir, "nobody.job"), 0, none) == 0;
    SysMem m;
    fails += sys_mem(m) != 0 || m.commit_total == 0 || m.phys_total == 0 || sys_cores() < 1;
    double boot = sys_boot_epoch();
    fails += !(boot > 1e9 && boot < (double)time(nullptr));
    std::fprintf(stderr, "  orch_proc selftest: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

}  // namespace orch

#endif  /* !_WIN32 */
