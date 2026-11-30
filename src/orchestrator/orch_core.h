#ifndef ORCH_CORE_H
#define ORCH_CORE_H

/* orch_core -- jobs, admission, supervision and the API of the orchestrator.
 *
 * A JOB is a command with declared resources (memory GB, CPU threads, a GPU,
 * named slots such as one bottom-up at a time), a priority, dependencies (run
 * after jobs that succeeded), an owner (an agent, the annotator, a person),
 * tags, an optional stop file (graceful stop), a timeout and log watchers.
 *
 * Admission: in priority order (then submission order), a ready job starts when
 * its slots and GPU are free, its threads fit under cpu_fraction of the cores,
 * and its memory fits in the machine's free commit less a reserve and less what
 * running jobs have claimed but not yet committed. A job that does not fit
 * keeps its memory and threads RESERVED, so smaller jobs behind it run only in
 * what is left over and cannot starve it. Each job runs under a hard memory
 * cap of its claim plus mem_cap_margin.
 *
 * A job ON ANOTHER MACHINE (resources.machine, a name from configs\machines.json;
 * 2026-10-12) runs its command there over SSH; what runs here is its controller
 * (scripts\orchestrator\remote_job.py). It holds its machine's slot, which is its
 * only limit: it neither waits for nor reserves this box's memory and threads,
 * so a big local job waiting for memory cannot starve it. Its local claim (the
 * controller's, at most kMachineClaimMaxGb, always hard-capped) still counts
 * once it runs, and it takes no card here.
 *
 * Watchers: a log line containing `contains` triggers `action`: note (an
 * event), stop (create the stop file), kill_ok (terminate and count the job
 * succeeded -- e.g. a bottom-up whose proposal.asr is written when its audit
 * starts), kill_fail.
 *
 * Status in words: a job says what it is doing with "[orch] stage <name>[: text]",
 * "[orch] status <text>" and "[orch] progress <0.42 | 42% | 3/7>" lines in its
 * log (an adopted job: in the log file its spec names), or through
 * POST /api/jobs/<id>/report or POST /api/report {pid} (any process of the job).
 * Every job also gets a summary sentence (state, time, memory, last output).
 *
 * State lives in state_dir: jobs/<id>.json, logs/<id>.log, exits/<id>.json
 * (the shim's exit codes), events.jsonl (the journal) and orchestrator_state.json
 * (next id, event seq, pause, the boot it ran under). orch_store writes them off
 * the scheduler's lock, durably. A restarted orchestrator re-opens running jobs
 * by their job-object names (each shim holds a duplicate handle, which keeps the
 * name alive); a job whose object cannot be re-opened is followed through its
 * shim process (recorded pid, else its command line); one that ended meanwhile
 * is settled from its exit sidecar.
 *
 * Recovery (2026-10-08, after a power outage and a RAID hang): a record that
 * comes back unreadable is set aside in jobs/corrupt/ and rebuilt from the
 * journal, and its id is never reused; a job that was running when the machine
 * went down is INTERRUPTED (not lost), its dependents keep waiting, and a
 * requeue runs it again under the same id (opt-in automatically, "on_reboot":
 * "requeue", with a crash-loop cap); admissions wait recovery_hold_s after a
 * reboot; the API answers reads from a snapshot and refuses changes with 503
 * while the scheduler is busy, so a client's retry never meets a stale request;
 * a submit_key makes a retried submit return the job it already made. */

#include "orch_http.h"
#include "orch_json.h"
#include "orch_machine.h"
#include "orch_memory.h"
#include "orch_proc.h"
#include "orch_store.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace orch {

struct Gpu { std::string name; int index = 0; double memory_gb = 0; std::string uuid; /* the machine file's, for its live load */ };

struct Config {
    uint16_t port = 8790;
    std::string state_dir;
    double memory_reserve_gb = 24;
    double cpu_fraction = 0.75;
    int cores = 0;                          /* the logical processors admission counts; 0 = the machine's (sys_cores).
                                             * Selftests only, not a config key (2026-10-25): they pin it, because on a
                                             * 2-vCPU CI runner the cap of 1 thread ran their jobs one at a time */
    double mem_cap_margin = 0.10;
    MemoryConfig memory_prediction;
    double stop_grace_s = 120;
    double tick_s = 0.5;
    std::vector<Gpu> gpus;
    std::map<std::string, int> slots;
    /* slot shares (2026-10-14; the user: "we shouldn't be hand-crafting watchers ... one source of watching which should
     * be the orch"): per slot, its owners' shares of the capacity. A job counts under the first entry whose tag it
     * carries or whose owner prefix its owner starts with. A job of a share at or over its share is passed over while
     * another share under its share has a ready job waiting for that slot; otherwise the slot goes by priority as
     * before (work-conserving). Jobs of no share are unaffected; empty = off. */
    struct SlotShare { std::string owner_prefix, tag; int share = 0; };
    std::map<std::string, std::vector<SlotShare>> slot_shares;
    /* offload (2026-11-03; the user: "With the new 2.5 gigabit connection working correctly, it now makes sense to use the
     * worker for ink inference and close-ups. Allow this to happen in the orch."). A job whose spec says resources.offload
     * may run HERE (its card, memory and threads, as any local job) or on one of these machines (configs\machines.json
     * names): admission places it on the first of them whose slot has room and that is neither down nor switched off,
     * else here (job_run_machine), and tells the job where (ORCH_MACHINE); the job's own code does its work there
     * (scripts\orchestrator\offload.py). There it holds the machine's slot and claims only resources.offload_mem_gb here
     * (its controller), like a job on another machine. An offloaded run that ends with kOffloadUnreachable marks its
     * machine down for offload_down_s (no offloading to it meanwhile) and runs again here, under its id. */
    std::vector<std::string> offload_machines;
    double offload_down_s = 600;
    /* interactive jobs (the same evening; the user: "they should continue to get priority over other non-interactive
     * jobs, even on the worker"): the owners whose jobs are the user's own work at the screen -- the annotator's close-ups
     * and buttons, the take-in's base maps, the ink explainer. On a slot listed in slot_interactive_extra they may hold
     * that many places beyond its capacity, places no other job ever takes: interactive work never waits for batch work
     * on that slot, and batch work keeps every place it had (job_interactive). */
    std::vector<std::string> interactive_owners;
    std::map<std::string, int> slot_interactive_extra;
    /* the machines' live state (2026-11-03, step 0 of "who has the capacity?"; the user: "we should basically try to push
     * stuff wherever and not care if it's a worker job or not; it's a question of 'who has the capacity'?"): every
     * machine_probe_s a prober thread asks each machine of configs\machines.json over ssh for its card memory, load and
     * memory (MachineProbe), never under the scheduler lock. Admission then offloads to a machine only while it answers
     * (machine_probe_failures consecutive failed probes = not answering) and has the job's card memory free:
     * resources.gpu_mem_gb, else offload_min_gpu_free_gb (0 = no check); each job placed in a pass draws it down. 0 = off. */
    double machine_probe_s = 0;
    double machine_probe_timeout_s = 20;
    int machine_probe_failures = 2;
    double offload_min_gpu_free_gb = 0;
    /* the runner of a placed portable job (step 1): the command the orchestrator launches here instead of the job's argv,
     * with the attempt file's path appended; empty = <root>\python\.venv\Scripts\python.exe -u <root>\scripts\orchestrator\
     * offload.py exec (Orchestrator::runner_argv). A placed portable attempt gets a stop file of its own, and a cancel of it
     * first asks the runner to stop the remote run (offload_cancel_grace_s), then kills it */
    std::vector<std::string> runner;
    double offload_cancel_grace_s = 20;
    /* placement by speed (2026-11-03, step 2 of the capacity plan; the user: "Speed, always."): when an offloaded or
     * portable job can start both here and on an offload machine now, it runs where its kind's measured run time is
     * shorter (Job::run_est_s: the median of its kind's newest runs per machine, an offloaded run's time with its
     * transfers; a machine without runs of the kind estimated by its speed factor, the median ratio over the kinds that ran
     * both there and here, once place_speed_min_kinds have). Here wins only when shorter by more than place_margin;
     * without estimates the machine goes first as before. A job never waits for a busy faster machine. */
    double place_margin = 0.10;
    int place_speed_min_kinds = 3;
    double recovery_hold_s = 600;           /* after a reboot no admissions for this long (resume starts them at once) */
    std::string on_reboot = "interrupt";    /* a job running when the machine went down: interrupt | requeue */
    int max_reboot_requeues = 2;            /* automatic requeues of one job by reboots in a row (a crash loop stops) */
    double status_save_s = 30;              /* a running job's status text reaches its record at most this often */
    double api_read_wait_s = 1;             /* an API read waits this long for the scheduler, then uses the snapshot */
    double api_write_wait_s = 15;           /* an API change waits this long, then answers 503 (clients wait 30 s) */
    bool start_paused = false;              /* serve --paused: no admissions until resume */
    /* GPU jobs of these owners LOCK their card, as a spec's resources.gpu_lock does (2026-10-08, user: "if the ink
     * explainer is running, it should *lock* the RTX Pro 4000 SF"): see job_locks_gpu */
    std::vector<std::string> gpu_lock_owners;
    /* where the cards came from (2026-10-10): the machine file, configs\machine.local.json or configs\machine.json
     * (orch_machine.h, shared with annotator.exe, inkaudit.exe and the Python side), else this config's own "gpus",
     * the layout before the machine file; the serve banner says which */
    std::string gpus_source;
    std::string root;                       /* the repo root: two directories above the config file (configs\orchestrator\) */
    /* the other machines (2026-10-12): configs\machines.json under the root (orch_machine.h). A broken file does not
     * stop serve -- a new engine that refused to start in the middle of a handover would leave nobody serving --:
     * machines_error says why, the banner and the status show it, and a job naming a machine is refused at submit */
    MachinesFile machines;
    std::string machines_error;
    /* CPU admission (2026-10-13; the user: "their proposal seems fine, tbh"). "claims": every running job counts its
     * claim against the cap (the engines before orchestrator_20261013_measured, and this default). "measured": serve
     * opens the CPU envelope (orch_proc.h) at cpu_fraction of the machine, and a RUNNING job inside it counts the cores
     * it uses (job_counted_threads); a job outside it counts its claim and lowers the envelope's cap by it, so all jobs
     * together stay under the cap. The claim stays every job's thread count (OMP_NUM_THREADS / VESUVIUS_THREADS). */
    std::string cpu_admission = "claims";
    double cpu_warmup_s = 300;              /* a job counts its claim this long after it starts (or is re-opened) */
    double cpu_window_s = 600;              /* its cores: the p90 of its CPU-time rates over this window ... */
    double cpu_sample_s = 10;               /* ... measured over steps at least this long */
    double cpu_margin = 0.10;               /* counted = ceil(max(p90, latest) x (1 + margin)), in [1, its claim] */
    int cpu_headroom_threads = 4;           /* measured admission keeps this much of the cap free: at the cap the envelope
                                             * throttles every job alike, and priority does not protect interactive work */
    /* a running job OUTSIDE the envelope (started by a previous engine, or its shim could not join): "measured" counts
     * the cores it uses (the user, 2026-10-13: "get the commit and CPU to match ... so we are not falsely stalled"),
     * and the envelope's cap shrinks by that, so the jobs inside and outside together stay under the cap; "claims"
     * counts its claim until it ends */
    std::string cpu_outside = "measured";
    /* memory admission (2026-10-13, the same goal): "claims": a running job holds back its whole claim less what it
     * commits (the engines before 20261013_measured, and this default). "measured": after mem_warmup_s a running job
     * without a hard memory cap holds back what it is expected to commit -- the larger of its hold (mem_decay_s) x
     * (1 + mem_margin) and its commit x (1 + mem_margin) + mem_pad_gb, raised to the memory autopilot's recommendation
     * while the run is below that learned peak, at most its claim (job_counted_mem_gb). A job on another machine keeps
     * its claim. memory_reserve_gb stays the floor under every admission, and while the machine's free commit is under
     * twice that reserve every claim counts again (the low-memory valve).
     * A job with a hard memory cap counted its whole claim until 2026-11-02 (the user: "clearly the memories on the orc
     * are bullshit again"): ten running jobs claimed 318 GB, committed 78 GB and held 226 GB back, so nothing was
     * admitted beside 160 GB of free RAM. Its cap bounds what it can grow to; it says nothing about what it uses, and an
     * uncapped job, which can grow past its claim, was already counted by its hold. mem_capped_claims true restores the
     * old rule. */
    std::string mem_admission = "claims";
    bool mem_capped_claims = false;
    /* the growth guard (2026-11-02, with the change above; vesuvius-c-9d with vesuvius-c-bd). Counted by its hold, a job
     * between two peaks lends out the room it will grow back into: the 1203 bottom-up 28766 claimed 140 GB, sat at 20-27
     * GB, and its earlier runs had peaked at 62-74 GB. The low-memory valve only stops NEW admissions, so jobs growing
     * together could still reach the 383.5 GB commit limit (2026-10-25: commit exhaustion killed every session). With the
     * guard, measured admission also keeps back the largest growth any ONE running job still has (job_mem_growth_gb: up
     * to its claim, or to its learned peak when the memory autopilot has one), so any one job can still reach it; the rest
     * of the unused claims are lent out. Nothing is added while the valve is open, because every claim counts then. */
    bool mem_growth_guard = false;
    double mem_warmup_s = 300;
    double mem_margin = 0.10;
    double mem_pad_gb = 0.5;
    /* the hold (2026-10-13, the user: "memory counts are still blocking things for insane reasons"): every poll carries
     * a job's hold to its commit, hold = commit + max(0, hold - commit) x exp(-dt / mem_decay_s), raised to any new peak,
     * instead of keeping the run's lifetime peak until it ends (a close-up at 2 GB held its 47 GB load peak for 20 min, a
     * fixer at 0.3 GB its 50 GB peak for 2 h). 0 = only the current commit. */
    double mem_decay_s = 600;
    /* the log tail (2026-10-13, the user: "why is the scheduler now hanging on scheduling job 6208?" -- a read of its log on
     * D: blocked through nine RAID controller resets and held every poll and admission for 341 s): job logs and exit files
     * are read on one thread per volume, never under the scheduler lock. A tick waits at most tail_wait_s for its pass's
     * reads -- a healthy disk answers in milliseconds, so read, decide and finish keep their order -- and a job found dead
     * ends once its exit file and a read of its log from after its death have come back. */
    double tail_wait_s = 0.05;
    /* record retention (2026-10-13, the user: "make sure we don't thrash on those job records. We don't actually *need*
     * to cart around more than 1000 job records at any time"): at start and after every pass, keep every job that has
     * not ended (undecided ones too), every job a waiting job runs after, and the newest max_records ended jobs; the
     * rest leave memory and their records move to <state dir>_archive\jobs (never deleted). 0 = keep everything. */
    int max_records = 0;
    /* the CPU autopilot (2026-10-13; vesuvius-c-05, for the user's goal "match ... what the CPU ... counts ... are
     * actually doing", carried through to admission). With "measured" admission a QUEUED job asks for what its kind
     * used before: ceil(claim x the p90, over its key's last cpu_autopilot_runs complete runs, of the fraction of their
     * claim they kept busy x (1 + cpu_margin)), in [1, its claim], once the key has cpu_autopilot_min_runs; a key without
     * that history asks for its claim. The key is the job's workload key (resources.mem_key) when it has one, else its
     * kind (job_cpu_kind). The job counts that request through its warm-up (raised by what it is measured to use), and
     * its claim stays its thread count (OMP_NUM_THREADS / VESUVIUS_THREADS). */
    bool cpu_autopilot = false;
    int cpu_autopilot_min_runs = 3;
    int cpu_autopilot_runs = 20;
    /* a measured running job counts max(its rate x (1 + cpu_margin), cpu_floor) cores, at most its claim, and admission
     * rounds up the SUM, not each job (vesuvius-c-05, 05:58: ten idle controllers at 0.00-0.07 cores counted a whole
     * thread each; the envelope already holds the cap) */
    double cpu_floor = 0.1;
    /* bounded backfill (2026-10-13; the user: "memory is 71.6 GB admittable; 161 of 384 GB committed. The smallest job
     * waiting for memory needs 4 GB"; vesuvius-c-05's design): a waiting job that does not fit what the jobs waiting ahead
     * of it leave may still start in what they have reserved when it is small (at most backfill_max_gb and
     * backfill_max_threads, after the CPU autopilot's request; no card), what is really free holds it, and the running
     * backfilled jobs together stay within backfill_pool_gb and backfill_pool_threads -- so a job waiting ahead is delayed
     * by at most that pool. backfill_max_gb 0 = off. */
    double backfill_max_gb = 0, backfill_pool_gb = 0;
    int backfill_max_threads = 0, backfill_pool_threads = 0;
    /* an idle card first (2026-10-16; the user: "Why do we have jobs waiting for the pro6000 when I can't figure out what's
     * running on the pro6000?", and 10-16 ~00:50 UTC: "why the hell is it waiting? pro6000 is free"). The PRO 6000 sat
     * idle 23:59-00:57 UTC with four jobs queued for it: the first of them needed 8 threads, every thread that freed went
     * to CPU-only jobs of higher priority (a 24-thread one among them), and the three behind it waited behind its
     * reservation. Now, at the start of a pass, a card that no job holds and no waiting lock job wants has a NEXT job: the
     * first ready local job in admission order that can use it (it names the card, or any) and whose slots have room.
     * When that job claims at most gpu_first_max_gb and gpu_first_max_threads (its admission request, after the CPU
     * autopilot), it is considered before every other job (the rest keep their order), so the card's work starts in the
     * first threads and memory that free; jobs it passes lose at most those bounds per card while it waits or runs. A
     * next job over the bounds moves nothing, and no job behind it takes its card (no inversion on the card). 0 = off. */
    double gpu_first_max_gb = 0;
    int gpu_first_max_threads = 0;
    /* the cards' live load (2026-10-16, same question): every gpu_sample_s a sampler thread asks the driver (NVML,
     * orch_proc.h gpu_load) for each card's utilization, memory and compute processes, never under the scheduler lock;
     * /api/status gpus[] shows it beside the jobs on the card and whether each has the card open. 0 = off. */
    double gpu_sample_s = 0;
};

/* a job on another machine claims only its controller's memory here (remote_job.py: Python, ssh, rsync), admitted
 * without waiting: this bounds what that may take */
constexpr double kMachineClaimMaxGb = 2.0;
/* an offloaded job's claim here while it runs on another machine (Config::offload_machines): its controller -- the job's
 * own Python, which pushes, follows the remote run and pulls -- by default; resources.offload_mem_gb, at most the max. A
 * claim up to kMachineClaimMaxGb is admitted without waiting for memory, as a job on another machine; a larger one only
 * where it fits what is available. */
constexpr double kOffloadClaimDefaultGb = 2.0;
constexpr double kOffloadClaimMaxGb = 64.0;
/* the exit code of an offloaded run whose machine could not be reached or could not take it (EX_TEMPFAIL, as
 * remote_job.py's "unreachable"): its machine is marked down for Config::offload_down_s and the job runs again here */
constexpr int kOffloadUnreachable = 75;
/* the exit code of a placed PORTABLE run whose runner found that this job cannot run on that machine (a path no mirror
 * reaches, a native tool without a build there): the job runs again here and is never placed there again; the machine is
 * not marked down */
constexpr int kOffloadRefused = 76;

/* config file -> Config (missing keys keep their defaults); nullptr or a diagnostic. The cards come from the machine
 * file under <root>\configs first (orch_machine.h); "machine": "none" keeps the config's own "gpus" (a scratch
 * service). A relative state_dir is under the repo root. */
const char *config_load(const std::string &path, Config &cfg);
int config_selftest();

/* the lock file that keeps one orchestrator per state directory (any session, any port); 0, or -1 with err */
int claim_state_dir(const std::string &state_dir, void *&handle, std::string &err);

struct Watch { std::string contains, action; bool fired = false; };

/* one stage a job reported: when it began and ended (empty while current) and its last status text */
struct JobStage { std::string name, started, ended, text; };

/* a run of a job that ended before a requeue started the next one */
struct JobAttempt {
    int attempt = 1;
    std::string state, reason, started, ended;
    int64_t exit_code = -1;
    double mem_peak_gb = 0;
    std::string memory_key;
    double mem_limit_gb = 0;
    bool memory_limit_hit = false;
    std::string machine;                    /* the machine an offloaded run was placed on (empty = here) */
};

/* an operator's change of a job's memory claim (POST /api/jobs/ID/claim): when, by whom and why, in which state and
 * attempt, from and to what claim, and the hard cap it applied (0 = the job has none, or it could not move) */
struct ClaimChange {
    std::string time, by, reason, state;
    double from_gb = 0, to_gb = 0, cap_gb = 0;
    int attempt = 1;
};

struct Job {
    int64_t id = 0;
    std::string name, owner, state = "queued", reason;
    std::vector<std::string> argv, tags;
    std::string cwd, stop_file;
    std::vector<std::pair<std::string, std::string>> env;
    double mem_gb = 1;
    double mem_requested_gb = 1, mem_limit_gb = 0;
    MemoryPolicy memory;
    std::string memory_history_key;         /* frozen per attempt; requeue may change its resources */
    Json memory_prediction;
    int threads = 1;
    std::string gpu = "none";               /* none | any | a configured GPU name */
    bool gpu_fallback = false;              /* prefer the requested card; otherwise admit on CPU */
    double gpu_wait_s = 120;                /* wait only for a known near-term release, at most this long */
    /* when this job became runnable (epoch s): the first admission pass that found it queued with its dependencies met
     * while admissions were open; 0 while it is not (or not yet seen). The gpu_wait_s budget counts from it, not from
     * the submission (2026-11-04, the user: "9b should change how the scheduler counts the GPU wait": a take-in prep
     * spent its 120 s behind its review and fell back to the CPU at once). Not persisted: a restart starts the budget
     * again, which errs toward the card. */
    double ready_since = 0;
    bool gpu_lock = false;                  /* resources.gpu_lock: the card is this job's alone (job_locks_gpu) */
    /* preemptible: a lock job waiting for this job's card may stop it (its stop_file, else at once) and requeue it
     * under its id; it then waits behind the lock job. Only jobs the orchestrator started; never a lock job. */
    bool preemptible = false;
    std::vector<std::string> slots;
    /* resources.machine: the other machine its command runs on (configs\machines.json; empty = this one). Its slot is
     * its only limit; its local claim is its controller's (see the comment at the top) */
    std::string machine;
    /* resources.offload (2026-11-03): the job may also run on an offload machine (Config::offload_machines) -- its code
     * reads ORCH_MACHINE and does its work there; resources.offload_mem_gb: its claim here while it runs there */
    bool offload = false;
    double offload_mem_gb = kOffloadClaimDefaultGb;
    /* resources.gpu_mem_gb (2026-11-03, the capacity contract): the card memory the job needs, wherever it runs; 0 = not
     * stated. Today it decides whether a machine's probed free card memory can take an offloaded job */
    double gpu_mem_gb = 0;
    /* the spec's "place" block (2026-11-03, step 1 of the capacity plan with vesuvius-c-70: one runner, job code that never
     * knows where it runs): present = PORTABLE. Admission may place the job on an offload machine as it places an offloaded
     * one; there the orchestrator launches the runner (Config::runner, scripts\orchestrator\offload.py exec <attempt.json>)
     * instead of argv, and the runner translates argv/env paths, pushes `inputs`, makes `exact` exact, runs argv there and
     * brings `outputs` back. place_python: the machine's venv key for argv[0] (configs\machines.json "pythons"; empty =
     * its default); place_engines: native tools or engine roles the worker must provide in bin_dir.
     * place_refused (runtime, persisted): machines whose runner refused this job (kOffloadRefused); never again */
    bool portable = false;
    std::vector<std::string> place_inputs, place_outputs, place_exact, place_engines, place_refused;
    std::string place_python;
    std::string placed_stop;                /* runtime, persisted: a placed portable attempt's stop file (its cancel) */
    /* placement by speed (step 2): (not persisted) the estimated run seconds of this job's kind per machine ("" = here),
     * refreshed before each admission pass; (persisted) why this attempt runs where it does */
    std::map<std::string, double> run_est_s;
    std::string placement;
    /* runtime, persisted: the machine admission placed THIS attempt on (empty = here), that machine's slot, and the claim
     * here it had before (the requeue that starts the next attempt restores it) */
    std::string placed, placed_slot;
    double placed_local_gb = 0;
    bool mem_cap = true;
    int priority = 0;
    std::vector<int64_t> after;
    /* after_ended (2026-10-16; vesuvius-c-4e's run reconcile, the user: "per stage, we look at the JSON source of truth
     * ... and based on *that* hand off the changes to the scheduler"): run once these jobs have ENDED, whatever their
     * outcome (succeeded, failed, cancelled, blocked, lost, interrupted) -- a reconcile after a stage must run most of
     * all when the stage failed. Never blocked by their outcome; an id not given yet blocks it, as in `after`, and an
     * archived one counts as ended (job_dependencies). */
    std::vector<int64_t> after_ended;
    double timeout_s = 0;
    std::vector<Watch> watch;
    Json meta;                              /* the submitter's own fields, kept verbatim */
    std::string submit_key;                 /* the client's idempotency key: a second submit with it returns this job */
    std::string on_reboot;                  /* "" (the config's), interrupt or requeue */
    /* runtime */
    std::string submitted, started, ended, gpu_assigned, job_name, log_path, exit_path;
    int64_t exit_code = -1;
    double mem_now_gb = 0, mem_peak_gb = 0, cpu_s = 0;
    uint64_t log_offset = 0;
    bool memory_limit_hit = false, cancel_requested = false, watch_ok = false, watch_fail = false;
    double started_at = 0, stop_deadline = 0;
    ProcHandle h;                           /* not persisted */
    bool adopted = false;                   /* re-opened after a restart: polled, no port events */
    /* an EXTERNAL job: a claim against a process tree the orchestrator did not start (spec "pid"); it counts the
     * tree's live commit, ends when the process exits, and is never killed (cancel releases the claim) */
    uint32_t external_pid = 0;
    uint64_t external_created = 0;          /* the process's creation time: a reused pid is not the same process */
    void *external_handle = nullptr;        /* not persisted */
    /* a managed job's shim (pid, creation time): after a restart that cannot re-open the job object, the job is
     * supervised through its shim process (found by pid, else by its command line) */
    uint32_t shim_pid = 0;
    uint64_t shim_created = 0;
    void *shim_handle = nullptr;            /* not persisted */
    bool shim_tracked = false;              /* not persisted */
    /* what the job says it is doing, in words: its current stage and status, its progress, the stages so far
     * (oldest first, at most 64), and the latest line of its log */
    std::string stage, status_text, status_time, last_line, last_line_time;
    double progress = -1;                   /* 0..1; -1 = not reported */
    std::vector<JobStage> stages;
    double status_saved_at = 0;             /* not persisted: status-only writes are batched (status_save_s) */
    bool status_dirty = false;              /* not persisted */
    /* recovery */
    int attempt = 1;                        /* the run this record is on; a requeue starts the next */
    std::vector<JobAttempt> attempts;       /* the runs before it (at most 32) */
    int reboot_interruptions = 0;           /* reboots in a row that ended its runs (the crash-loop guard) */
    int64_t preempted_by = 0;               /* the lock job that is stopping this run: when it ends it is requeued */
    int64_t rev = 0;                        /* bumped by every write of the record: the journal's copy wins when newer */
    std::vector<ClaimChange> claim_changes; /* operator changes of the claim, oldest first (at most 16) */
    std::string launch_gpu;                 /* not persisted: the card a starting job was admitted with */
    std::string saved_reason_kind;          /* not persisted: the kind of reason its record holds */
    /* the CPU it uses (not persisted; measured admission): cpu_s samples at least cfg.cpu_sample_s apart over the last
     * cfg.cpu_window_s, the latest step's rate and the window's p90 in cores (-1 = none yet), and whether it runs
     * inside the CPU envelope (1), outside it (0: a previous engine started it, or its shim could not join) or -1 */
    std::deque<std::pair<double, double>> cpu_samples;
    double cpu_cores = -1, cpu_p90 = -1;
    int envelope = -1;
    bool warm = false;                      /* not persisted: re-opened after a restart, started a warm-up or more ago */
    /* the memory hold (Config::mem_decay_s) in GB, when it was set (now_seconds()) and the commit then -- the level its
     * excess decays toward; -1 = not sampled yet, the lifetime peak stands in. Persisted with the record's other writes,
     * never on its own (mem_hold_gb, mem_hold_epoch, mem_hold_base_gb) */
    double mem_hold_gb = -1, mem_hold_t = 0, mem_hold_base_gb = 0;
    /* not persisted: the log tail -- when the run was first seen dead (0 = alive), whether its exit file and a read of its
     * log from after that are in (it ends then), and the exit file's answer */
    double dead_at = 0;
    bool exit_read = false, exit_have = false, log_drained = false;
    uint32_t exit_code_read = 0;
    /* the CPU autopilot: the run's largest window p90 in cores (persisted as cpu_peak_cores; -1 = not measured), and (not
     * persisted) its key, the threads it asks admission for (0 = its claim), the complete runs and p90 fraction that
     * request learned from, and what admission counted when it started (0 = its claim) */
    double cpu_peak = -1;
    std::string cpu_key;
    int cpu_request = 0, cpu_learned_runs = 0, admitted_threads = 0;
    double cpu_learned_fraction = -1;
    bool backfilled = false;                /* this run was started by bounded backfill (persisted: the pool survives a restart) */
};

Json job_to_json(const Job &j);
const char *job_from_spec(const Json &spec, Job &j);   /* a submitted spec; nullptr or a diagnostic */
const char *job_from_json(const Json &js, Job &j);     /* a stored record */

/* A job that LOCKS its card (its spec's resources.gpu_lock, or its owner is in the config's gpu_lock_owners; a job
 * without a GPU never does):
 *   - it is considered before every job that is not a lock job (then by priority, then id);
 *   - while it waits for a named card, the card is RESERVED for it: no other job is admitted to it;
 *   - while it runs, the card is LOCKED: nothing is admitted to it, and adopting a process onto it is refused.
 * Admission already gives a card to one job at a time; the lock closes the side door (an adopted process takes a busy
 * card: 2026-10-08, three adopted analysis runs held the PRO 4000 while the user's explain waited). */
bool job_locks_gpu(const Job &j, const Config &cfg);

/* the machine a job runs on: its resources.machine, or the one admission placed an offloaded attempt on; empty = here */
inline const std::string &job_run_machine(const Job &j) { return !j.machine.empty() ? j.machine : j.placed; }
/* the slots a job holds while it runs: its own, and an offloaded attempt's machine slot */
std::vector<std::string> job_run_slots(const Job &j);
/* an interactive job: its owner is one of Config::interactive_owners */
bool job_interactive(const Job &j, const Config &cfg);

/* job states: waiting (queued, held), active (starting, running, stopping), ended. An ended job is FINAL (succeeded,
 * failed, cancelled, blocked) or UNDECIDED (lost, interrupted): its outcome is unknown or was cut short, so its
 * dependents keep waiting until someone requeues or cancels it. */
bool state_active(const std::string &s);
bool state_final(const std::string &s);
bool state_undecided(const std::string &s);
bool state_ended(const std::string &s);

/* a queued job's dependencies: READY when every `after` job succeeded and every `after_ended` job has ended (any state);
 * BLOCKED (why = the reason) when an `after` job ended in a final state other than succeeded, or a named job is unknown;
 * else WAITING (why = what for: an undecided `after` job first, then "waiting for dependencies", then the first
 * after_ended job still running or waiting, "waiting for dependencies (job N to end)"). find: a job by id, or nullptr.
 * An after_ended job that is not in memory but whose id is below next_id HAS ended: only ended records leave for the
 * archive (max_records) and ids are never reused -- so a reconcile submitted after its stage's record was archived
 * still runs. For `after` such a job is looked up in the archive (2026-11-17): archived(id) gives its archived record's
 * final state, or "" when there is none. Succeeded satisfies it, another final state blocks ("dependency N failed
 * (archived)"), and no record leaves it unknown. Retention keeps only a QUEUED or HELD job's dependencies, so before
 * this a requeue of a failed job whose dependency had been archived since was blocked ("dependency N is unknown").
 * archived may be empty: nothing is looked up. */
enum class DepState { ready, waiting, blocked };
DepState job_dependencies(const Job &j, const std::function<const Job *(int64_t)> &find,
                          const std::function<std::string(int64_t)> &archived, int64_t next_id, std::string &why);
/* Job::ready_since for a queued job found ready in an admission pass: set at the first pass that finds it so while
 * admissions are open (`admitting`), kept after that, cleared while admissions are closed (paused, recovery hold). */
void note_ready(Job &j, bool admitting, double now_epoch);

/* ---- admission (pure) ---- */
struct Usage {
    std::map<std::string, double> gpu_available_in_s; /* conservative ETA; absent/negative = unknown */
    int threads = 0;
    std::map<std::string, int> slots;
    std::map<std::string, std::vector<int>> share_running;   /* slot -> running jobs per share (Config::slot_shares order) */
    std::map<std::string, bool> gpus_busy;
    std::map<std::string, int64_t> gpus_locked;   /* card -> the active job that locks it */
    std::map<std::string, std::vector<int64_t>> gpu_jobs;   /* card -> the active jobs on it, by id (waiting reasons name them) */
    double claimed_uncommitted_gb = 0;      /* running jobs' claims beyond what they have committed */
    int threads_claimed = 0;                /* the running local jobs' claims (threads is what admission counts) */
    int threads_outside = 0;                /* what the running local jobs outside the CPU envelope count */
    double cores_busy = 0;                  /* the cores the running local jobs use (measured) */
    double claims_uncommitted_gb = 0;       /* what claims alone would hold back (claimed_uncommitted_gb is counted) */
    double growth_guard_gb = 0;             /* the largest growth one running local job still has (Config::mem_growth_guard) */
    int64_t growth_guard_job = 0;           /* ... and that job */
    double backfill_gb = 0;                 /* the running backfilled jobs' memory claims ... */
    int backfill_threads = 0;               /* ... and the threads admission counted for them */
    /* the offload machines (Config::offload_machines) that take no offloaded job now, and why: down after an unreachable
     * run until a time, switched off through the API, or not answering its probe (Orchestrator::offload_blocked) */
    std::map<std::string, std::string> offload_blocked;
    /* each probed machine's free card memory in GB from its latest good probe (Config::machine_probe_s); absent = unknown,
     * no check */
    std::map<std::string, double> machine_gpu_free_gb;
};

/* one machine's latest probe (Config::machine_probe_s) */
struct MachineProbe {
    bool ok = false;
    std::string error;
    double at = 0;                          /* now_seconds() when the probe ended; 0 = never */
    double ok_at = 0;                       /* ... and of the latest good one */
    double latency_s = 0;
    double gpu_free_gb = -1, gpu_total_gb = -1, gpu_util_pct = -1;
    double load1 = -1, mem_available_gb = -1, gpu_numa_free_gb = -1;
    int cores = 0;
    int failures = 0;                       /* failed probes in a row */
};
/* a probe's output (machine_probe_command) -> p's measures: 0, or -1 when it holds no card line */
int machine_probe_parse(const std::string &text, MachineProbe &p);

/* the prober: one thread, its own lock, never the scheduler's; it holds a reference, so an ending orchestrator only asks
 * it to stop */
struct MachineProber {
    std::mutex mu;
    std::condition_variable cv;
    bool stop = false;
    double interval_s = 30, timeout_s = 20;
    std::vector<RemoteMachine> machines;
    std::string out_dir;                    /* where each probe's output lands (<state>/probes) */
    std::map<std::string, MachineProbe> probes;
};
struct Machine { double commit_free_gb = 0, commit_total_gb = 0; int cores = 1; };
struct Decision { int64_t id; bool launch; std::string reason, gpu, reserves; /* reserves: the card a waiting lock job keeps */
                  bool backfill = false; /* launched by bounded backfill */
                  double held_gb = 0;    /* free memory this waiting job keeps from the jobs behind it */
                  std::string first_for; /* the idle card it was considered first for (Config::gpu_first_max_gb) */
                  std::string machine;   /* an offloaded launch: the machine it was placed on (Config::offload_machines) */
                  std::string placement; /* an offloaded or portable launch: where it runs and why (step 2) */ };
/* placement by speed (step 2): run seconds per job kind and machine ("" = here) -> each machine's speed factor (the median,
 * over the kinds with runs both there and here, of its median over here's), for machines with at least min_kinds such
 * kinds; and one job kind's estimates per machine (its own medians, a missing side from the other through the factor) */
std::map<std::string, double> machine_speed_factors(const std::map<std::string, std::map<std::string, std::vector<double>>> &history,
                                                    int min_kinds);
std::map<std::string, double> run_estimates_for(const std::map<std::string, std::map<std::string, std::vector<double>>> &history,
                                                const std::string &key, const std::vector<std::string> &machines,
                                                const std::map<std::string, double> &factors);
std::vector<Decision> plan_admission(const std::vector<const Job *> &ready, const Usage &usage, const Machine &m,
                                     const Config &cfg);
/* the share (index into Config::slot_shares[slot]) a job counts under on a slot, or -1 */
int slot_share_of(const Config &cfg, const std::string &slot, const Job &j);
/* the threads a running local job counts against the CPU cap: its claim under "claims" admission, while it starts, in its
 * warm-up, without a measurement, or outside an open CPU envelope; else ceil(max(p90, latest) x (1 + cpu_margin)) of
 * its measured cores, at least 1 and at most its claim. A job on another machine counts 0 here. */
double job_counted_threads(const Job &j, const Config &cfg, double now, bool envelope_open);
/* a running job's cpu_s at `now`: keep a sample once cpu_sample_s has passed, drop the ones older than the window, and
 * refresh cpu_cores (the latest step's rate) and cpu_p90 (the window's steps) */
void job_cpu_sample(Job &j, const Config &cfg, double now);
/* the memory a running local job holds back for itself at admission, in GB: its claim under "claims" admission, with a
 * hard memory cap, on another machine, while it starts or in its warm-up; else what it is expected to commit (see
 * Config::mem_admission), at most its claim. Admission holds back this less what it commits now. */
double job_counted_mem_gb(const Job &j, const Config &cfg, double now);
/* how much more a running local job may still commit than admission counts for it (Config::mem_growth_guard): up to its
 * claim, or to its learned peak (the memory autopilot's ready recommendation) when that is lower. 0 under "claims"
 * admission, for a job on another machine, and while the job counts its whole claim (starting, warm-up). */
double job_mem_growth_gb(const Job &j, const Config &cfg, double now);
/* a running job's memory hold carried to `now` (never below its commit), and one poll's update of it: `peak_since_gb` is
 * a peak its accounting saw since the last poll (0 = none) */
double job_mem_hold(const Job &j, const Config &cfg, double now);
void job_mem_sample(Job &j, const Config &cfg, double now, double peak_since_gb);
/* the low-memory valve: measured memory admission with the machine's free commit under twice the reserve */
bool mem_valve_open(double commit_free_gb, const Config &cfg);

/* the log tail's work (Orchestrator::tail_cycle): a job's log from an offset, or its exit file */
struct TailRequest {
    int64_t id = 0;
    int attempt = 0;
    bool exit = false;                      /* the exit file, not the log */
    bool final = false;                     /* the job was found dead: answer even when nothing is new */
    std::string path;
    uint64_t offset = 0;
};
struct TailResult {
    int64_t id = 0;
    int attempt = 0;
    bool exit = false, final = false;
    uint64_t offset = 0, consumed = 0;      /* read from `offset`; the bytes consumed (whole lines, or an 8 MB line skipped) */
    bool reset = false;                     /* the log is shorter than `offset`: replaced or truncated -- read it from 0 */
    bool eof = false;                       /* nothing was left after what this read saw */
    std::string text;                       /* the whole lines read */
    bool have = false;                      /* an exit file: read, and its code */
    uint32_t code = 0;
    double cpu_s = -1;                      /* and the job's CPU seconds, when its shim counted them (POSIX) */
};
/* the I/O of one request, without a lock: what the old watch_log read, or proc_read_exit */
void tail_read(const TailRequest &q, TailResult &r);
/* the volume a path is on ("D:", "\\server\share", "" for a relative path): one reader per volume */
std::string volume_of(const std::string &path);
/* one volume's reader: what the scheduler wants this pass and the pass it finished (Orchestrator::tail_mu_), its thread,
 * and its own record of answers the scheduler has not applied yet ((job, kind) -> the offset read) */
struct TailWorker {
    std::string volume;
    std::thread th;
    std::vector<TailRequest> wanted;
    uint64_t gen = 0, done = 0;
    double busy_since = 0;                  /* now_seconds() a pass began, 0 between passes */
    std::map<std::pair<int64_t, int>, uint64_t> pending;
};
/* the claim audit's job kind (scripts\orchestrator_claim_audit.py kind()): the owner up to its first ':' (then ':*'), and
 * the name without parenthesised and bracketed parts, with box ids as <box>, scroll names as <scroll>, band coordinates
 * dropped, block ids as <blk> and numbers not after a letter as '#', whitespace folded, at most 70 bytes */
std::string job_cpu_kind(const std::string &name, const std::string &owner);
/* a job's CPU autopilot key: "workload:<mem_key>" when it has one, else "kind:" + job_cpu_kind */
std::string job_cpu_key(const Job &j);
/* the fraction of its claim a finished run kept busy: its peak cores (cpu_peak) over its claim, or its mean cores for a run
 * shorter than three sample steps; -1 when it is not a complete local run (succeeded, exit 0) or was not measured */
double job_cpu_fraction(const Job &j, const Config &cfg);
/* the request from a key's fractions (oldest first): ceil(claim x p90 of the last cpu_autopilot_runs x (1 + cpu_margin))
 * in [1, claim] once there are cpu_autopilot_min_runs, else 0 (ask for the claim); *p90_out = the p90 or -1 */
int cpu_learned_request(const std::vector<double> &fractions, int claim, const Config &cfg, double *p90_out);

/* the cards' live load (Config::gpu_sample_s): one sampler thread, its own lock, never the scheduler's. The thread holds
 * a reference too, so an orchestrator that ends (a handover's exit) only asks it to stop and never waits on the driver. */
struct GpuSampler {
    std::mutex mu;
    std::condition_variable cv;
    bool stop = false;
    double interval_s = 5;
    std::vector<Gpu> cards;
    std::map<std::string, GpuLoad> load;    /* card name -> its latest sample */
    double sampled_at = 0;                  /* now_seconds() of the latest pass, 0 = none yet */
};

class Orchestrator {
public:
    ~Orchestrator();                              /* closes its handles and writes what is queued; never stops a job */
    int init(const Config &cfg, std::string &err);
    void tick();                                  /* one scheduling pass */
    void run_forever();                           /* tick every cfg.tick_s */
    HttpResponse handle(const HttpRequest &req);  /* the API */
    /* direct calls (the API and tests); each takes the scheduler lock */
    int64_t submit(const Json &spec, std::string &err, bool *duplicate = nullptr);
    bool cancel(int64_t id, std::string &err);
    /* end a job now (2026-10-08, user: "let me kill a job on the HTML webpage"): a waiting or undecided job is
     * cancelled, a managed one is killed (its job object), an ADOPTED one has its process tree terminated (the pid is
     * checked against its creation time first) and is cancelled; *killed = processes terminated (adopted) */
    bool kill(int64_t id, std::string &err, int *killed = nullptr);
    bool stop(int64_t id, std::string &err);
    /* back to the queue under the same id (failed, lost, interrupted, cancelled or blocked): the record keeps the run
     * that ended, the next run gets its own exit file and job object, its log goes on; blocked dependents come back
     * with it. opts: {reason, after, priority, mem_gb, threads, hold}, any of them. */
    bool requeue(int64_t id, const Json &opts, std::string &err);
    Json status();
    Json job_json(int64_t id, bool &found);
    /* a status report {stage?, text?, progress?} for job `id`, or (id 0) for the running job whose process tree holds
     * `pid`; the job's id or -1 with err */
    int64_t report(int64_t id, uint32_t pid, const Json &body, std::string &err);
    void set_paused(bool p, const std::string &why = "");
    Json events_since(int64_t seq, double wait_s);
    std::string state_of(int64_t id);
    bool flush_files(double timeout_s);           /* wait until the writer has every queued write on disk */
    /* POST /api/handover runs this after its files are flushed (default: the process exits; jobs run on) -- tests
     * replace it */
    void set_handover_exit(std::function<void()> f) { handover_exit_ = std::move(f); }
    /* selftest hooks: hold the scheduler lock as a stalled tick would; slow every file write */
    void test_hold_lock(double seconds);
    void test_tail_hook(std::function<void(const std::string &)> hook);   /* called before every log-tail read */
    /* the cards' live load: start the sampler thread (serve, when Config::gpu_sample_s > 0); a selftest's sample instead */
    void start_gpu_sampler();
    void test_gpu_load(const std::string &card, const GpuLoad &load);
    double test_job_cap_gb(int64_t id);           /* the cap a running job's job object enforces now (0 = none) */
    void test_writer_delay(double seconds);
    /* offloading to a machine (Config::offload_machines): switch it on or off (POST /api/machines/NAME/offload {enabled,
     * reason}; kept in the state file, so a restart or a handover keeps it), and end a down mark early (enabled true
     * clears it). 0, or the HTTP status with err */
    int set_offload(const std::string &machine, bool enabled, const std::string &reason, std::string &err);
    /* the machines' prober: start its thread (serve, when Config::machine_probe_s > 0); a selftest's probe instead */
    void start_machine_prober();
    void test_machine_probe(const std::string &machine, const MachineProbe &p);
private:
    struct Launch;
    struct Snapshot;
    struct Recovery;
    using Lock = std::unique_lock<std::timed_mutex>;
    bool lock_for(Lock &lk, double seconds);
    HttpResponse busy_reply();
    int64_t submit_locked(const Json &spec, std::string &err, bool *duplicate);
    bool cancel_locked(int64_t id, std::string &err);
    bool kill_locked(int64_t id, std::string &err, int *killed);
    /* a lock job waits for `card`: stop and requeue the jobs on it when every one of them is preemptible; appends to
     * reason what it did or why it could not */
    void preempt_for(const Job &lock, const std::string &card, std::string &reason);
    bool stop_locked(int64_t id, std::string &err);
    std::map<std::string, int64_t> gpu_reservations();   /* card -> the waiting lock job it is reserved for */
    bool requeue_locked(int64_t id, const Json &opts, std::string &err);
    int64_t report_locked(int64_t id, uint32_t pid, const Json &body, std::string &err);
    void set_paused_locked(bool p, const std::string &why);
    Json status_locked();
    Json job_json_locked(const Job &j);
    /* POST /api/jobs/ID/claim {mem_gb, reason, by}: the HTTP status; out = the job, err = why not */
    int set_claim_locked(Job &j, const Json &body, Json &out, std::string &err);
    Json list_entry(const Job &j);
    void requeue_job(Job &j, const std::string &reason, bool hold);
    void revive_dependents(int64_t id);
    void reconcile(Job &j, Recovery &rec);
    bool restarted_since(const std::string &iso) const;
    std::string job_object_name(const Job &j) const;
    std::string exit_path_for(const Job &j) const;
    bool admissions_open(double now_epoch);
    void persist(Job &j);
    void set_reason(Job &j, const std::string &reason);
    void event(const Job &j, const std::string &what);
    void service_event(const std::string &what, const std::string &reason);
    void save_state();
    void finish(Job &j, const std::string &state, const std::string &reason);
    void refresh_memory(bool force = false);
    Json predict_memory(const Job &j) const;
    HttpResponse board_post(const Json &body);  /* caller holds mu_; journal and message ids share event_seq_ */
    Json board_read(const HttpRequest &req);    /* waits only on ev_mu_, never the scheduler */
    Launch prepare_launch(Job &j, const std::string &gpu, const std::string &machine = std::string());
    /* offloading: the machines that take no offloaded job now and why (Usage::offload_blocked); a machine marked down
     * after an offloaded run could not reach it (until now + Config::offload_down_s); the status of each offload machine */
    std::map<std::string, std::string> offload_blocked();
    void mark_machine_down(const std::string &machine, const std::string &why);
    Json offload_json(const std::string &machine);
    std::map<std::string, std::string> offload_off_;          /* machine -> why offloading to it is switched off */
    std::shared_ptr<MachineProber> machine_prober_;           /* null = no probes */
    std::map<std::string, MachineProbe> machine_probes();     /* a copy of the latest probes (the prober's lock only) */
    /* run times per job kind and machine (2026-11-03, step 0): key (job_cpu_key) -> machine ("" = here) -> the seconds of
     * its newest successful runs (at most 20), rebuilt with the CPU autopilot from the records */
    std::map<std::string, std::map<std::string, std::vector<double>>> run_history_;
    std::map<std::string, double> machine_speed_;             /* machine -> its speed factor (machine_speed_factors) */
    Json run_estimates(const Job &j) const;                   /* {here|machine: median seconds} of j's kind */
    std::vector<std::string> runner_argv() const;             /* the runner of a placed portable job (Config::runner) */
    std::map<std::string, std::pair<double, std::string>> machine_down_;   /* machine -> (epoch it is down until, why) */
    void run_launch(Launch &l);
    void complete_launch(Launch &l);
    void tail_cycle();
    void apply_tail(Job &j, const TailResult &r);
    void tail_worker(TailWorker *w);
    void scan_status(Job &j, const std::string &text);
    void apply_report(Job &j, const std::string *stage, const std::string *text, double progress);
    void kill_job(Job &j, uint32_t code);
    Usage usage_now();
    void publish_snapshot(bool force);
    void busy(const std::string &what);
    Json health_json();
    Config cfg_;
    Store store_;
    std::timed_mutex mu_;                         /* the scheduler lock: jobs_, next_id_, pause; never held over disk writes */
    std::map<int64_t, Job> jobs_;
    std::map<std::string, int64_t> submit_keys_;
    std::map<std::string, std::vector<MemorySample>> memory_samples_;
    bool memory_dirty_ = true;
    double memory_refreshed_ = 0;
    int64_t next_id_ = 1;
    bool paused_ = false;
    std::string paused_reason_, paused_since_;
    double hold_until_ = 0;                       /* epoch seconds: the recovery hold after a reboot */
    double started_ = 0;
    double boot_epoch_ = 0;                       /* when the machine booted (epoch seconds) */
    bool previous_boot_differs_ = false;          /* the state file was written under another boot */
    /* the CPU envelope (cpu_admission "measured"): open, its name, its hard cap in threads, why it is not open */
    bool envelope_open_ = false;
    double envelope_threads_ = -1;
    std::string envelope_name_, envelope_error_;
    void update_envelope(const Usage &u, int cores);
    size_t archived_records_ = 0;                 /* records moved to the archive by this serve (max_records) */
    void retire_records();
    /* archived jobs' final states, for `after` (job_dependencies): this serve's retirements, and an earlier serve's read
     * once from <state dir>_archive\jobs\<id>.json. Archived records never change, so an entry never goes stale. */
    std::map<int64_t, std::string> archived_state_;
    std::string archived_state(int64_t id);
    std::map<std::string, std::vector<double>> cpu_fractions_;    /* the CPU autopilot: key -> complete runs' fractions */
    void refresh_cpu_autopilot(bool rebuild);
    Json recovery_;                               /* what init found and did */
    bool snap_dirty_ = true;
    double snap_built_ = 0;
    std::mutex snap_mu_;                          /* guards snap_ only */
    std::shared_ptr<const Snapshot> snap_;
    std::mutex ev_mu_;                            /* the events: their own lock, so long polls never touch mu_ */
    std::condition_variable ev_cv_;
    std::deque<Json> events_;
    std::deque<Json> board_;                  /* newest 2000 messages, recovered independently of recent events */
    int64_t event_seq_ = 0;
    std::map<std::string, int64_t> gpu_reserved_; /* card -> the waiting lock job the last admission pass kept it for */
    double held_for_waiting_gb_ = 0;              /* free memory the last admission pass kept for waiting jobs */
    std::map<int64_t, std::string> gpu_first_;    /* the last admission pass's idle-card-first jobs -> their card */
    /* the cards' live load: the sampler (null = none), and each GPU job's processes as last read (status_locked reads a
     * job object at most every few seconds; an adopted job's tree is a process-table walk) */
    std::shared_ptr<GpuSampler> gpu_sampler_;
    std::map<int64_t, std::pair<double, std::vector<uint32_t>>> gpu_job_pids_;
    Json gpus_json(const Usage &u);
    /* the log tail (tail_cycle): a reader per volume, what each pass wants and what came back (tail_mu_, never held over a
     * read), and the selftests' stalled disk */
    std::mutex tail_mu_;
    std::condition_variable tail_cv_, tail_done_cv_;
    std::vector<std::unique_ptr<TailWorker>> tail_workers_;
    std::vector<TailResult> tail_results_;
    bool tail_stop_ = false;
    std::function<void(const std::string &)> tail_hook_;
    /* a handover to a new engine is under way: no tick changes anything and every change is answered 503 */
    std::atomic<bool> handing_over_{false};
    std::function<void()> handover_exit_;
    std::mutex busy_mu_;                          /* what the scheduler is doing, for the API when it is stuck */
    std::string busy_what_;
    double busy_since_ = 0, last_tick_end_ = 0;
};

int core_selftest(const std::string &self_exe);

}  // namespace orch

#endif
