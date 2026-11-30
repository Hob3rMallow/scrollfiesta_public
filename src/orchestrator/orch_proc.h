#ifndef ORCH_PROC_H
#define ORCH_PROC_H

/* orch_proc -- supervised processes (Windows Job Objects) and the machine's resources.
 *
 * Every orchestrated job runs in its own NAMED job object, so a restarted
 * orchestrator can re-open it; the job object carries a hard memory cap (a job
 * that grows past its claim fails its own allocations instead of exhausting
 * the machine's commit, PHerc0211 21^3 2026-10-06) and holds every process the
 * command starts at below-normal priority. The job is not killed when the
 * orchestrator exits.
 *
 * The job's first process is a SHIM (this executable, `shim`): it starts the
 * real command, waits for it and writes its exit code to a sidecar file, so a
 * job that ends while the orchestrator is down still has its exit code.
 *
 * POSIX (orch_proc_posix.cpp, the toolchain port 2026-10-13): the job is the shim's SESSION and process tree. The
 * shim leads a new session, is never the orchestrator's child (it outlives it like a job object), and is the
 * subreaper of everything the command starts, so it lives exactly as long as any process of the job. A job's name
 * is the path of its JOB FILE (the shim's pid, start time and boot, its cap): a restarted orchestrator re-opens the
 * job from it. The memory cap is POLLED (the resident + swapped private memory of the tree; over the cap at two
 * polls in a row, the command's processes are killed and the shim records the signal), so it ends a job instead of
 * failing its allocations; proc_caps() says which. No CPU envelope. */

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace orch {

struct ProcSpec {
    std::vector<std::string> argv;                              /* UTF-8; argv[0] is the program */
    std::string cwd;                                            /* empty = the orchestrator's */
    std::vector<std::pair<std::string, std::string>> env;       /* overrides of the inherited environment */
    std::string log_path;                                       /* stdout + stderr, appended */
    std::string exit_path;                                      /* the shim's exit-code sidecar */
    std::string job_name;                                       /* named job object (re-adoption) */
    uint64_t mem_cap = 0;                                       /* bytes; 0 = no cap */
    uint64_t completion_key = 0;                                /* the job id, on the monitor's completion port */
};

struct ProcHandle {
    void *job = nullptr;
    void *process = nullptr;        /* the shim */
    uint32_t pid = 0;
    uint64_t created = 0;           /* the shim's creation time */
    bool enveloped = false;         /* the shim joined the CPU envelope before its own job object (proc_envelope_open) */
};

struct ProcStatus {
    bool alive = false;             /* any process of the job still runs */
    uint64_t mem_now = 0, mem_peak = 0;
    uint32_t processes = 0;
    double cpu_seconds = 0;
};

/* 0 on success; err gets a reason otherwise */
int proc_launch(const ProcSpec &spec, ProcHandle &h, std::string &err);
int proc_poll(const ProcHandle &h, ProcStatus &st);
int proc_kill(const ProcHandle &h, uint32_t code);
/* move a running job's hard memory cap (its job object's JobMemoryLimit, in bytes), keeping its other limits; 0 on
 * success, else err says why. A cap below what the job commits makes its next allocation fail: the caller checks. */
int proc_set_mem_limit(const ProcHandle &h, uint64_t bytes, std::string &err);
/* the job object's memory cap in bytes (0 = none); 0 on success */
int proc_mem_limit(const ProcHandle &h, uint64_t &bytes);
/* re-open a job a previous orchestrator started; 0 when it still exists */
int proc_adopt(const std::string &job_name, uint64_t completion_key, ProcHandle &h);
void proc_close(ProcHandle &h);
/* THE CPU ENVELOPE (2026-10-13, admission by measured cores; the user: "their proposal seems fine, tbh"). One NAMED
 * parent job object with a hard CPU-rate cap. While it is open, proc_launch puts each shim into it BEFORE the job's own
 * object, so every job's object is nested under it and all of them together use at most the cap of the machine's
 * cycles, whatever they claim and however many wake at once: measured admission counts what jobs use, and the envelope
 * keeps the CPU cap (a thermal limit since the 2026-10-11 outage) a cap. Each shim gets a duplicate handle to it, so its
 * name lives as long as any job in it and a restarted serve opens this envelope instead of making a second one with a
 * cap of its own. No other limit, never kill-on-close: jobs survive handovers as before. A shim that cannot join runs
 * outside it (enveloped false); the launch never fails for the envelope. */
int proc_envelope_open(const std::string &name, std::string &err);        /* created, or the live one opened; 0 ok */
/* its hard cap: `threads` logical processors' worth of the cycles of `cores` (at least 1/10000 of them); 0 ok */
int proc_envelope_set_threads(double threads, int cores, std::string &err);
double proc_envelope_threads(int cores);    /* its hard cap in threads; -1 when it is not open or has none */
bool proc_envelope_is_open();
/* 1 when the job's processes are in the envelope, 0 when they are not (or no envelope is open), -1 when it cannot be told */
int proc_in_envelope(const ProcHandle &h);
void proc_envelope_close();                 /* the selftests' reset; serve keeps it open for its life */
/* the shim's exit sidecar: 0 and *code when present. cpu_s, when given: the CPU seconds of the whole job as its shim
 * counted them (POSIX, where nothing else counts the processes that have ended), -1 when the file has none */
int proc_read_exit(const std::string &exit_path, uint32_t &code, double *cpu_s = nullptr);

/* Job notifications from the completion port: memory-limit hits and the end of
 * a job's last process. Returns false when nothing is pending. */
enum ProcEvent { PROC_EVENT_NONE, PROC_EVENT_MEMORY_LIMIT, PROC_EVENT_EMPTY };
bool proc_next_event(uint64_t &key, ProcEvent &ev);

/* External processes (a claim against a process tree the orchestrator did not
 * start). open: a handle and the process's creation time (0 when it does not
 * exist, or when `created` is given and differs: the pid was reused). poll:
 * alive, else its exit code. tree_private: the private commit of the process
 * and every descendant, from one process-table snapshot. */
int proc_external_open(uint32_t pid, uint64_t expect_created, void *&handle, uint64_t &created);
int proc_external_poll(void *handle, bool &alive, uint32_t &exit_code);
void proc_external_close(void *&handle);
struct ProcTable { std::vector<std::pair<uint32_t, uint32_t>> pid_parent; std::vector<std::string> names; /* image names, same order */ };
int proc_table(ProcTable &t);
uint64_t proc_tree_private(const ProcTable &t, uint32_t root);
/* terminate a process and all its descendants (children first); the number terminated */
int proc_kill_tree(uint32_t root, uint32_t code);
/* the same for a process known by its creation time (an adopted job's): -1 when root is gone or its pid now belongs to
 * another process, else the number terminated (2026-10-08, user: "let me kill a job on the HTML webpage") */
int proc_kill_tree_checked(uint32_t root, uint64_t expect_created, uint32_t code);
/* root and its descendants as (pid, image name), root first; empty when root is gone or not expect_created's */
std::vector<std::pair<uint32_t, std::string>> proc_tree_names(uint32_t root, uint64_t expect_created);
/* the first of `roots` among pid and its live ancestors (a parent must be older than its child), else 0 */
uint32_t proc_ancestor_in(const ProcTable &t, uint32_t pid, const std::vector<uint32_t> &roots);
/* the running shim of a job, found by its command line (`... shim <exit_path> ...`); 0 when found */
int proc_find_shim(const std::string &exit_path, uint32_t &pid);
/* the processes of a managed job: the ids its job object holds now (pids replaced); 0, or -1 when they cannot be read */
int proc_job_pids(const ProcHandle &h, std::vector<uint32_t> &pids);
/* root and its live descendants from one process-table snapshot, root first (empty when root is gone) */
std::vector<uint32_t> proc_tree_pids(const ProcTable &t, uint32_t root);

/* A CARD'S LIVE LOAD (2026-10-16; the user: "Why do we have jobs waiting for the pro6000 when I can't figure out what's
 * running on the pro6000?" -- the job admitted to it took 15 minutes to open it, its Python imports crawling off a busy
 * D:, and nothing showed which job held the card or that it had not touched it). Asked of the NVIDIA driver's management
 * library (nvml.dll from System32, loaded at the first call; never by starting nvidia-smi). A card is found by its uuid
 * (the machine file's), else by its nvidia-smi index. compute_pids: the processes with a context on the card -- on a WDDM
 * display card the desktop's own processes are among them; compute_pids_ok false when the driver's list could not be
 * read safely. ok false: error says why (no driver, no such card). */
struct GpuLoad {
    bool ok = false;
    std::string error;
    double util_pct = -1, mem_util_pct = -1, mem_used_gb = -1, mem_total_gb = -1;
    bool compute_pids_ok = false;
    std::vector<uint32_t> compute_pids;
};
int gpu_load(const std::string &uuid, int index, GpuLoad &out);     /* 0 when out.ok */

#ifdef _WIN32
/* the shim (`orchestrator shim <exit_path> <command line>`) */
int proc_shim_main(const std::string &exit_path, const std::wstring &command_line);

/* Windows command-line quoting (the inverse of CommandLineToArgvW) */
std::wstring proc_quote(const std::wstring &arg);
std::wstring widen(const std::string &s);
std::string narrow(const std::wstring &s);
#else
/* the shim: args = {"shim", <exit_path>, <program>, <args>...} */
int proc_shim_main(const std::vector<std::string> &args);
#endif

/* what this OS's supervision can do (the selftests and the status page branch on it) */
struct ProcCaps {
    bool hard_cap = false;           /* the memory cap fails the job's allocations (a job object); else it is polled and ends the job */
    bool envelope = false;           /* a CPU envelope can be opened */
    bool stranger_exit_code = false; /* the exit code of a process the orchestrator did not start can be read */
};
ProcCaps proc_caps();
/* proc_external_poll's exit code of an ended process whose code cannot be read (not the orchestrator's child, POSIX) */
const uint32_t PROC_EXIT_UNKNOWN = 0xFFFFFFFFu;

/* a plain child process, the selftests' stand-in for a process the orchestrator did not start: argv[0] is the
 * program; its output to out_path (appended), or inherited when empty. wait: true when it ended within `seconds`
 * (and *code, when given, its exit code); kill: ends it if it still runs; close: releases it (never kills) */
struct ProcChild { void *handle = nullptr; uint32_t pid = 0; };
int proc_child_start(const std::vector<std::string> &argv, const std::string &out_path, ProcChild &c);
bool proc_child_wait(ProcChild &c, double seconds, uint32_t *code = nullptr);
void proc_child_kill(ProcChild &c);
void proc_child_close(ProcChild &c);

/* the machine */
struct SysMem { uint64_t commit_total = 0, commit_free = 0, phys_total = 0, phys_free = 0; };
int sys_mem(SysMem &m);
int sys_cores();
double sys_boot_epoch();             /* when the machine booted, in seconds since the epoch */
std::string now_iso();
double now_seconds();                /* steady clock */

int proc_selftest(const std::string &self_exe);

}  // namespace orch

#endif
