/* orch_machine.h -- the machine file: this box's cards by hardware id, and what each card is for.
 *
 * configs\machine.local.json (gitignored: a box's own copy), else configs\machine.json, under the repo root. It is the
 * ONE place a card is named by hardware id (docs/toolchain-port.md, 2026-10-10; user: "the GPU configuration should,
 * for everybody's sanity, probably go into a config file somewhere"). Every tool of the annotation toolchain reads it:
 *   - the orchestrator takes its cards from it (name, nvidia-smi index, memory; CUDA_VISIBLE_DEVICES gets the index
 *     under CUDA_DEVICE_ORDER=PCI_BUS_ID), before its own config's "gpus";
 *   - annotator.exe and inkaudit.exe ask the orchestrator for the card a ROLE names ("annotation": retrains and base
 *     maps; "explain": the ink explainer's jobs, locked);
 *   - the Python side (fl10_ink_hunt.GPUS / role_uuid) pins a role's uuid for a run outside the orchestrator.
 *
 *   {"gpus": [{"name": "pro6000", "index": 1, "uuid": "GPU-...", "memory_gb": 96, "batch": 32, "fraction": 0.25}, ...],
 *    "roles": {"annotation": "pro6000", "explain": "pro4000"}}
 *
 * A role may name "any" (any free card; a direct run then pins nothing). Without a machine file every role lookup
 * answers the caller's fallback, "any", so the tools still work on a box that has not been described yet. */
#pragma once

#include <map>
#include <string>
#include <vector>

namespace orch {

struct MachineGpu {
    std::string name;       /* the orchestrator's name for the card: a job's resources.gpu */
    int index = 0;          /* nvidia-smi / PCI-bus order: what an orchestrator job gets in CUDA_VISIBLE_DEVICES */
    std::string uuid;       /* "GPU-...": what a Python run outside the orchestrator pins */
    double memory_gb = 0;
    int batch = 0;          /* fl10_ink_hunt's per-card tuning (0 = its default) */
    double fraction = 0;
};

struct MachineFile {
    std::string path;                            /* the file that was read; empty = no machine file */
    std::vector<MachineGpu> gpus;
    std::map<std::string, std::string> roles;    /* role -> a card's name, or "any" */
    /* "path_map": {prefix written on another machine: the same tree here} (scripts/toolchain_env.py local_path; the
     * GUI tools' ann::local_path); keys beginning with '_' are comments */
    std::vector<std::pair<std::string, std::string>> path_map;
};

/* machine.local.json, else machine.json, under <root>\configs: 0 with m filled (empty when there is no file); -1 with
 * err when a file exists but does not parse, or a role names a card the file does not list */
int machine_load(const std::string &root, MachineFile &m, std::string &err);
/* the text of a machine file -> m: 0, or -1 with err */
int machine_parse(const std::string &text, MachineFile &m, std::string &err);
/* the card a role names ("any" passes through), or fallback when the machine has no such role */
std::string machine_role_gpu(const MachineFile &m, const std::string &role, const std::string &fallback = "any");
/* the card of that name, or nullptr */
const MachineGpu *machine_gpu(const MachineFile &m, const std::string &name);
/* one line for a log: where the cards came from, the cards, the roles */
std::string machine_summary(const MachineFile &m);
int machine_selftest();

/* SSH workers have a matching checkout. A job can select a worker with resources.machine or allow the scheduler
 * to choose one with place. The controller relays the command, logs and declared inputs and outputs over SSH.
 * The worker's slot sets its capacity.
 *
 *   {"machines": {"worker": {"ssh": "compute-box", "slot": "worker_jobs", "root": "scrollfiesta", "bin_dir": "install/bin"}}}
 *
 * bin_dir names the compiled tools directory on the worker, absolute or relative to its checkout.
 * A key that begins with '_' is a comment. */
struct RemoteMachine {
    std::string name;                   /* resources.machine */
    std::string slot;                   /* every job on it holds this slot: its capacity is the config's, else 1 */
    std::string ssh, arch, ssh_client;
    std::string bin_dir;                /* optional worker-side executable directory */
    int gpu_numa_node = -1;             /* optional separate GPU-memory NUMA node */
    int gpu_index = 0;                  /* the device probed for the worker slot */
    std::vector<std::string> gpus;      /* its cards' names, for the status */
    int slot_capacity = 1;
};

struct MachinesFile {
    std::string path;                   /* the file that was read; empty = there is none */
    std::vector<RemoteMachine> machines;
};

/* <root>\configs\machines.json: 0 with f filled (empty when there is no file); -1 with err when the file exists but
 * does not parse, or a machine lacks its ssh alias or its slot */
int machines_load(const std::string &root, MachinesFile &f, std::string &err);
/* the text of a machines file -> f: 0, or -1 with err */
int machines_parse(const std::string &text, MachinesFile &f, std::string &err);
/* the machine of that name, or nullptr */
const RemoteMachine *machines_find(const MachinesFile &f, const std::string &name);
/* one line for a log: where the machines came from and each one's slot */
std::string machines_summary(const MachinesFile &f);

}  /* namespace orch */
