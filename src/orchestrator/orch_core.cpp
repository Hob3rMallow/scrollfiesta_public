#include "orch_core.h"
#include "orch_dashboard.h"
#include "orch_machine.h"
#include "orch_sys.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>                    /* the CPU envelope's selftest */
#endif

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <regex>
#include <set>
#include <thread>

namespace orch {

static const double kGB = 1024.0 * 1024.0 * 1024.0;

/* ---- files ---------------------------------------------------------------- */

static void append_line(const std::string &path, const std::string &line)
{
    FILE *f = sys_fopen(path, "ab");
    if (!f) return;
    fwrite(line.data(), 1, line.size(), f);
    fputc('\n', f);
    fclose(f);
}

static bool make_dirs(const std::string &path)
{
    return sys_make_dirs(path);
}

static bool file_exists(const std::string &path)
{
    return sys_exists(path);
}

/* the names (not paths) of the files in dir matching pattern */
static std::vector<std::string> list_names(const std::string &dir, const char *pattern)
{
    return sys_list_files(dir, pattern);
}

/* the job id a state file is named after: "273.json", "273.log", "12_a2.json" -> 273, 273, 12; 0 for other names */
static int64_t leading_id(const std::string &name)
{
    size_t i = 0;
    while (i < name.size() && i < 15 && name[i] >= '0' && name[i] <= '9') i++;
    return i ? std::atoll(name.substr(0, i).c_str()) : 0;
}

/* a record's file name: "<id>.json", or its temp file "<id>.json.tmp" (tmp = true); 0 for anything else */
static int64_t record_id(const std::string &name, bool &tmp)
{
    size_t i = 0;
    while (i < name.size() && i < 15 && name[i] >= '0' && name[i] <= '9') i++;
    std::string rest = name.substr(i);
    tmp = rest == ".json.tmp";
    return i && (tmp || rest == ".json") ? std::atoll(name.substr(0, i).c_str()) : 0;
}

static uint64_t file_size(const std::string &path)
{
    return sys_file_size(path);
}

/* a short stable tag of the state directory, so two orchestrators on different
 * state directories never share job-object names */
static std::string dir_tag(const std::string &dir)
{
    uint32_t h = 2166136261u;
    for (char c : dir) { h ^= (uint8_t)tolower((unsigned char)c); h *= 16777619u; }
    char buf[16];
    std::snprintf(buf, sizeof buf, "%08x", h);
    return buf;
}

/* "2026-10-07T05:14:03Z" -> seconds since the epoch; 0 when it does not parse */
static double iso_epoch(const std::string &s)
{
    int Y = 0, M = 0, D = 0, h = 0, m = 0, sec = 0;
    if (std::sscanf(s.c_str(), "%d-%d-%dT%d:%d:%d", &Y, &M, &D, &h, &m, &sec) != 6) return 0;
    struct tm t = {};
    t.tm_year = Y - 1900;
    t.tm_mon = M - 1;
    t.tm_mday = D;
    t.tm_hour = h;
    t.tm_min = m;
    t.tm_sec = sec;
    return sys_timegm(&t);
}

static std::string iso_from_epoch(double t)
{
    time_t tt = (time_t)t;
    struct tm g;
    if (!sys_gmtime(tt, &g)) return "";
    char buf[32];
    strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%SZ", &g);
    return buf;
}

/* "2026-10-08T18:00:00Z" -> "20261008T180000Z" (a file-name stamp) */
static std::string file_stamp()
{
    std::string out;
    for (char c : now_iso()) if (c != '-' && c != ':') out += c;
    return out;
}

static std::string trim(const std::string &s)
{
    size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
    return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
}

int claim_state_dir(const std::string &state_dir, void *&handle, std::string &err)
{
    handle = nullptr;
    if (!make_dirs(state_dir)) { err = "cannot create the state directory " + state_dir; return -1; }
    std::string path = state_dir + ORCH_SEP "orchestrator.lock";
    /* write access shared with no one (POSIX: an exclusive lock): a second orchestrator on this directory -- from any
     * session, on any port -- cannot take it; readers can */
#ifdef _WIN32
    std::string me = "pid " + std::to_string(sys_pid()) + " since " + now_iso() + "\r\n";
#else
    std::string me = "pid " + std::to_string(sys_pid()) + " since " + now_iso() + "\n";
#endif
    bool elsewhere = false;
    std::string why;
    if (sys_lock_file(path, me, handle, elsewhere, why)) {
        std::string who;
        store_read(path, who);
        err = elsewhere ? "another orchestrator is serving " + state_dir + (who.empty() ? "" : " (" + trim(who) + ")")
                        : "cannot open " + path + " (" + why + ")";
        return -1;
    }
    return 0;
}

/* ---- config and jobs ---------------------------------------------------------- */

static std::string parent_dir(const std::string &p)
{
    size_t s = p.find_last_of("\\/");
    return s == std::string::npos ? std::string() : p.substr(0, s);
}

/* the repo root of a config file: configs\orchestrator\orchestrator.json lives two directories below it ("." when
 * the path has fewer parts, i.e. the service was started from the root) */
static std::string config_root(const std::string &path)
{
    std::string r = parent_dir(parent_dir(parent_dir(path)));
    return r.empty() ? "." : r;
}

static bool path_is_absolute(const std::string &p)
{
    return (p.size() > 1 && p[1] == ':') || (!p.empty() && (p[0] == '\\' || p[0] == '/'));
}

const char *config_load(const std::string &path, Config &cfg)
{
    static std::string s_err;                   /* a diagnostic with content (the machine file's) outlives the call */
    std::string text;
    if (!store_read(path, text)) return "cannot read the config";
    Json j;
    if (const char *e = json_parse(text, j)) return e;
    if (j.type != Json::Object) return "the config is not an object";
    cfg.root = config_root(path);
    cfg.port = (uint16_t)j.i64("port", cfg.port);
    cfg.state_dir = j.str("state_dir", cfg.state_dir);
    cfg.memory_reserve_gb = j.num("memory_reserve_gb", cfg.memory_reserve_gb);
    cfg.cpu_fraction = j.num("cpu_fraction", cfg.cpu_fraction);
    cfg.cpu_admission = j.str("cpu_admission", cfg.cpu_admission);
    cfg.cpu_warmup_s = j.num("cpu_warmup_s", cfg.cpu_warmup_s);
    cfg.cpu_window_s = j.num("cpu_window_s", cfg.cpu_window_s);
    cfg.cpu_sample_s = j.num("cpu_sample_s", cfg.cpu_sample_s);
    cfg.cpu_margin = j.num("cpu_margin", cfg.cpu_margin);
    cfg.cpu_headroom_threads = (int)j.i64("cpu_headroom_threads", cfg.cpu_headroom_threads);
    cfg.cpu_outside = j.str("cpu_outside", cfg.cpu_outside);
    cfg.mem_admission = j.str("mem_admission", cfg.mem_admission);
    cfg.mem_warmup_s = j.num("mem_warmup_s", cfg.mem_warmup_s);
    cfg.mem_capped_claims = j.flag("mem_capped_claims", cfg.mem_capped_claims);
    cfg.mem_growth_guard = j.flag("mem_growth_guard", cfg.mem_growth_guard);
    cfg.mem_margin = j.num("mem_margin", cfg.mem_margin);
    cfg.mem_pad_gb = j.num("mem_pad_gb", cfg.mem_pad_gb);
    cfg.mem_decay_s = j.num("mem_decay_s", cfg.mem_decay_s);
    cfg.tail_wait_s = j.num("tail_wait_s", cfg.tail_wait_s);
    cfg.max_records = (int)j.i64("max_records", cfg.max_records);
    cfg.cpu_autopilot = j.flag("cpu_autopilot", cfg.cpu_autopilot);
    cfg.cpu_autopilot_min_runs = (int)j.i64("cpu_autopilot_min_runs", cfg.cpu_autopilot_min_runs);
    cfg.cpu_autopilot_runs = (int)j.i64("cpu_autopilot_runs", cfg.cpu_autopilot_runs);
    cfg.cpu_floor = j.num("cpu_floor", cfg.cpu_floor);
    cfg.backfill_max_gb = j.num("backfill_max_gb", cfg.backfill_max_gb);
    cfg.backfill_max_threads = (int)j.i64("backfill_max_threads", cfg.backfill_max_threads);
    cfg.backfill_pool_gb = j.num("backfill_pool_gb", cfg.backfill_pool_gb);
    cfg.backfill_pool_threads = (int)j.i64("backfill_pool_threads", cfg.backfill_pool_threads);
    cfg.gpu_first_max_gb = j.num("gpu_first_max_gb", cfg.gpu_first_max_gb);
    cfg.gpu_first_max_threads = (int)j.i64("gpu_first_max_threads", cfg.gpu_first_max_threads);
    cfg.gpu_sample_s = j.num("gpu_sample_s", cfg.gpu_sample_s);
    cfg.mem_cap_margin = j.num("mem_cap_margin", cfg.mem_cap_margin);
    if (const Json *m = j.get("memory_prediction"))
        if (const char *e = memory_config_read(*m, cfg.memory_prediction)) return e;
    cfg.stop_grace_s = j.num("stop_grace_s", cfg.stop_grace_s);
    cfg.tick_s = j.num("tick_s", cfg.tick_s);
    cfg.recovery_hold_s = j.num("recovery_hold_s", cfg.recovery_hold_s);
    cfg.on_reboot = j.str("on_reboot", cfg.on_reboot);
    cfg.max_reboot_requeues = (int)j.i64("max_reboot_requeues", cfg.max_reboot_requeues);
    cfg.status_save_s = j.num("status_save_s", cfg.status_save_s);
    cfg.api_read_wait_s = j.num("api_read_wait_s", cfg.api_read_wait_s);
    cfg.api_write_wait_s = j.num("api_write_wait_s", cfg.api_write_wait_s);
    cfg.start_paused = j.flag("start_paused", cfg.start_paused);
    if (const Json *lo = j.get("gpu_lock_owners")) {
        cfg.gpu_lock_owners.clear();
        for (const Json &x : lo->a) if (x.type == Json::String) cfg.gpu_lock_owners.push_back(x.s);
    }
    /* the cards: the machine file first -- configs\machine.local.json, else configs\machine.json under the repo root
     * (orch_machine.h: the one place a card is named by hardware id, shared with annotator.exe, inkaudit.exe and the
     * Python side; 2026-10-10) -- else this config's own "gpus", the layout before the machine file. A "gpus" left
     * here is ignored once the machine file names cards; "machine": "none" keeps this config's own list (a scratch
     * service whose config lives elsewhere) */
    MachineFile machine;
    if (j.str("machine") != "none") {
        std::string merr;
        if (machine_load(cfg.root, machine, merr)) { s_err = merr; return s_err.c_str(); }
    }
    if (!machine.gpus.empty()) {
        cfg.gpus.clear();
        for (const MachineGpu &g : machine.gpus) {
            Gpu gpu; gpu.name = g.name; gpu.index = g.index; gpu.memory_gb = g.memory_gb; gpu.uuid = g.uuid; cfg.gpus.push_back(gpu);
        }
        cfg.gpus_source = machine.path;
    } else if (const Json *g = j.get("gpus")) {
        cfg.gpus.clear();
        for (const Json &x : g->a) {
            Gpu gpu; gpu.name = x.str("name"); gpu.index = (int)x.i64("index"); gpu.memory_gb = x.num("memory_gb"); gpu.uuid = x.str("uuid");
            cfg.gpus.push_back(gpu);
        }
        cfg.gpus_source = path;
    }
    if (const Json *s = j.get("slots")) {
        cfg.slots.clear();
        for (const auto &kv : s->o) cfg.slots[kv.first] = (int)std::llround(kv.second.n);
    }
    if (const Json *ss = j.get("slot_shares")) {
        cfg.slot_shares.clear();
        for (const auto &kv : ss->o) {
            if (kv.first.compare(0, 1, "_") == 0) continue;               /* "_doc..." keys */
            for (const Json &x : kv.second.a) {
                Config::SlotShare sh;
                sh.owner_prefix = x.str("owner_prefix");
                sh.tag = x.str("tag");
                sh.share = (int)x.i64("share", -1);
                if ((sh.owner_prefix.empty() && sh.tag.empty()) || sh.share < 0)
                    return "slot_shares: every entry needs an owner_prefix or a tag, and a share >= 0";
                cfg.slot_shares[kv.first].push_back(sh);
            }
        }
    }
    /* offload and interactive jobs (2026-11-03): the machines an offloaded job may run on, how long one stays down after an
     * unreachable run, the interactive owners and their extra places per slot. A name configs\machines.json does not list
     * is kept and never placed on (the status says why): a broken machines file must not stop a serve in a handover */
    if (const Json *om = j.get("offload_machines")) {
        if (om->type != Json::Array) return "offload_machines is an array of machine names (configs\\machines.json)";
        cfg.offload_machines.clear();
        for (const Json &x : om->a) {
            if (x.type != Json::String || x.s.empty()) return "offload_machines is an array of machine names (configs\\machines.json)";
            cfg.offload_machines.push_back(x.s);
        }
    }
    cfg.offload_down_s = j.num("offload_down_s", cfg.offload_down_s);
    if (!std::isfinite(cfg.offload_down_s) || cfg.offload_down_s < 0) return "offload_down_s must be >= 0 (seconds)";
    cfg.machine_probe_s = j.num("machine_probe_s", cfg.machine_probe_s);
    cfg.machine_probe_timeout_s = j.num("machine_probe_timeout_s", cfg.machine_probe_timeout_s);
    cfg.machine_probe_failures = (int)j.i64("machine_probe_failures", cfg.machine_probe_failures);
    cfg.offload_min_gpu_free_gb = j.num("offload_min_gpu_free_gb", cfg.offload_min_gpu_free_gb);
    if (const Json *rn = j.get("runner")) {
        if (rn->type != Json::Array) return "runner is an array of strings (the command a placed portable job's attempt file is appended to)";
        cfg.runner.clear();
        for (const Json &x : rn->a) {
            if (x.type != Json::String || x.s.empty()) return "runner is an array of non-empty strings";
            cfg.runner.push_back(x.s);
        }
    }
    cfg.offload_cancel_grace_s = j.num("offload_cancel_grace_s", cfg.offload_cancel_grace_s);
    cfg.place_margin = j.num("place_margin", cfg.place_margin);
    cfg.place_speed_min_kinds = (int)j.i64("place_speed_min_kinds", cfg.place_speed_min_kinds);
    if (!(cfg.place_margin >= 0) || !(cfg.place_margin < 1) || cfg.place_speed_min_kinds < 1)
        return "place_margin must be in [0, 1) and place_speed_min_kinds >= 1";
    if (!(cfg.offload_cancel_grace_s >= 0) || !std::isfinite(cfg.offload_cancel_grace_s)) return "offload_cancel_grace_s must be >= 0";
    if (!(cfg.machine_probe_s >= 0) || (cfg.machine_probe_s > 0 && cfg.machine_probe_s < 5) || !(cfg.machine_probe_timeout_s >= 1) ||
        cfg.machine_probe_failures < 1 || !(cfg.offload_min_gpu_free_gb >= 0))
        return "machine_probe_s must be 0 (off) or at least 5, machine_probe_timeout_s >= 1, machine_probe_failures >= 1, offload_min_gpu_free_gb >= 0";
    if (const Json *io = j.get("interactive_owners")) {
        if (io->type != Json::Array) return "interactive_owners is an array of owner names";
        cfg.interactive_owners.clear();
        for (const Json &x : io->a) {
            if (x.type != Json::String || x.s.empty()) return "interactive_owners is an array of owner names";
            cfg.interactive_owners.push_back(x.s);
        }
    }
    if (const Json *ie = j.get("slot_interactive_extra")) {
        if (ie->type != Json::Object) return "slot_interactive_extra maps a slot to its extra places for interactive jobs";
        cfg.slot_interactive_extra.clear();
        for (const auto &kv : ie->o) {
            if (kv.first.compare(0, 1, "_") == 0) continue;               /* "_doc..." keys */
            if (kv.second.type != Json::Number || !(kv.second.n >= 0) || kv.second.n > 1024 || kv.second.n != std::floor(kv.second.n))
                return "slot_interactive_extra: every slot's extra places are a whole number >= 0";
            cfg.slot_interactive_extra[kv.first] = (int)kv.second.n;
        }
    }
    /* the other machines, configs\machines.json (orch_machine.h; 2026-10-12): never fatal (Config::machines_error) */
    cfg.machines_error.clear();
    if (machines_load(cfg.root, cfg.machines, cfg.machines_error) == 0) {
        cfg.machines_error.clear();
        for (const RemoteMachine &m : cfg.machines.machines)
            cfg.slots.emplace(m.slot, m.slot_capacity);
        if (!j.get("offload_machines"))
            for (const RemoteMachine &m : cfg.machines.machines) cfg.offload_machines.push_back(m.name);
    }
    if (cfg.state_dir.empty()) return "the config names no state_dir";
    if (!path_is_absolute(cfg.state_dir)) cfg.state_dir = cfg.root + ORCH_SEP + cfg.state_dir;    /* relative: under the repo root */
    if (!(cfg.cpu_fraction > 0 && cfg.cpu_fraction <= 1)) return "cpu_fraction must be in (0, 1]";
    if (cfg.cpu_admission != "claims" && cfg.cpu_admission != "measured") return "cpu_admission must be claims or measured";
    if (!(cfg.cpu_warmup_s >= 0) || !(cfg.cpu_sample_s > 0) || !(cfg.cpu_window_s >= cfg.cpu_sample_s) || !(cfg.cpu_margin >= 0) ||
        cfg.cpu_headroom_threads < 0)
        return "cpu_warmup_s, cpu_margin and cpu_headroom_threads must be >= 0, cpu_sample_s > 0 and cpu_window_s >= cpu_sample_s";
    if (cfg.cpu_outside != "claims" && cfg.cpu_outside != "measured") return "cpu_outside must be claims or measured";
    if (cfg.mem_admission != "claims" && cfg.mem_admission != "measured") return "mem_admission must be claims or measured";
    if (!(cfg.mem_warmup_s >= 0) || !(cfg.mem_margin >= 0) || !(cfg.mem_pad_gb >= 0) || !(cfg.mem_decay_s >= 0))
        return "mem_warmup_s, mem_decay_s, mem_margin and mem_pad_gb must be >= 0";
    if (!(cfg.tail_wait_s >= 0) || cfg.tail_wait_s > 5) return "tail_wait_s must be within 0 .. 5";
    if (cfg.max_records < 0) return "max_records must be >= 0 (0 = keep every record)";
    if (!(cfg.backfill_max_gb >= 0) || !(cfg.backfill_pool_gb >= 0) || cfg.backfill_max_threads < 0 || cfg.backfill_pool_threads < 0)
        return "backfill_max_gb, backfill_max_threads, backfill_pool_gb and backfill_pool_threads must be >= 0";
    if (!(cfg.gpu_first_max_gb >= 0) || cfg.gpu_first_max_threads < 0 || (cfg.gpu_first_max_gb > 0 && cfg.gpu_first_max_threads < 1))
        return "gpu_first_max_gb must be >= 0 (0 = off), and gpu_first_max_threads >= 1 when it is on";
    if (!(cfg.gpu_sample_s >= 0) || (cfg.gpu_sample_s > 0 && cfg.gpu_sample_s < 1))
        return "gpu_sample_s must be 0 (off) or at least 1";
    if (cfg.cpu_autopilot_min_runs < 1 || cfg.cpu_autopilot_runs < cfg.cpu_autopilot_min_runs)
        return "cpu_autopilot_min_runs must be >= 1 and cpu_autopilot_runs >= cpu_autopilot_min_runs";
    if (cfg.on_reboot != "interrupt" && cfg.on_reboot != "requeue") return "on_reboot is interrupt or requeue";
    if (!(cfg.tick_s > 0)) return "tick_s must be positive";
    if (!std::isfinite(cfg.mem_cap_margin) || cfg.mem_cap_margin < 0 || cfg.mem_cap_margin > 1)
        return "mem_cap_margin must be in [0, 1]";
    return nullptr;
}

static Json str_array(const std::vector<std::string> &v)
{
    Json a = Json::array();
    for (const auto &s : v) a.push(Json::string(s));
    return a;
}

Json job_to_json(const Job &j)
{
    Json o = Json::object();
    o.set("id", Json::number((double)j.id));
    o.set("name", Json::string(j.name));
    o.set("owner", Json::string(j.owner));
    o.set("state", Json::string(j.state));
    o.set("reason", Json::string(j.reason));
    o.set("argv", str_array(j.argv));
    o.set("cwd", Json::string(j.cwd));
    Json env = Json::object();
    for (const auto &kv : j.env) env.set(kv.first, Json::string(kv.second));
    o.set("env", env);
    Json res = Json::object();
    res.set("mem_gb", Json::number(j.mem_gb));
    res.set("mem_requested_gb", Json::number(j.mem_requested_gb));
    memory_policy_write(res, j.memory);
    res.set("threads", Json::number(j.threads));
    res.set("gpu", Json::string(j.gpu));
    if (j.gpu_fallback) {
        res.set("gpu_fallback", Json::boolean(true));
        res.set("gpu_wait_s", Json::number(j.gpu_wait_s));
    }
    if (j.gpu_lock) res.set("gpu_lock", Json::boolean(true));
    res.set("slots", str_array(j.slots));
    if (!j.machine.empty()) res.set("machine", Json::string(j.machine));
    if (j.offload) {                                      /* only when set: other records stay byte-identical */
        res.set("offload", Json::boolean(true));
        res.set("offload_mem_gb", Json::number(j.offload_mem_gb));
    }
    if (j.gpu_mem_gb > 0) res.set("gpu_mem_gb", Json::number(j.gpu_mem_gb));
    if (j.portable) {                                     /* step 1: the files a portable job reads and writes */
        Json pl = Json::object();
        pl.set("inputs", str_array(j.place_inputs));
        pl.set("outputs", str_array(j.place_outputs));
        pl.set("exact", str_array(j.place_exact));
        if (!j.place_python.empty()) pl.set("python", Json::string(j.place_python));
        pl.set("engines", str_array(j.place_engines));
        o.set("place", pl);
    }
    if (!j.place_refused.empty()) o.set("place_refused", str_array(j.place_refused));
    if (!j.placed_stop.empty()) o.set("placed_stop", Json::string(j.placed_stop));
    if (!j.placement.empty()) o.set("placement", Json::string(j.placement));
    o.set("resources", res);
    if (!j.placed.empty()) {                              /* this attempt runs on another machine (offloaded) */
        o.set("placed", Json::string(j.placed));
        o.set("placed_slot", Json::string(j.placed_slot));
        o.set("placed_local_gb", Json::number(j.placed_local_gb));
    }
    o.set("mem_cap", Json::boolean(j.mem_cap));
    o.set("priority", Json::number(j.priority));
    if (j.preemptible) o.set("preemptible", Json::boolean(true));
    if (j.preempted_by) o.set("preempted_by", Json::number((double)j.preempted_by));
    Json after = Json::array();
    for (int64_t a : j.after) after.push(Json::number((double)a));
    o.set("after", after);
    if (!j.after_ended.empty()) {                         /* only when set: other records stay byte-identical */
        Json ae = Json::array();
        for (int64_t a : j.after_ended) ae.push(Json::number((double)a));
        o.set("after_ended", ae);
    }
    o.set("tags", str_array(j.tags));
    o.set("stop_file", Json::string(j.stop_file));
    o.set("timeout_s", Json::number(j.timeout_s));
    if (j.cpu_peak >= 0) o.set("cpu_peak_cores", Json::number(j.cpu_peak));
    if (j.backfilled) o.set("backfilled", Json::boolean(true));
    if (j.mem_hold_gb >= 0 && state_active(j.state)) {
        o.set("mem_hold_gb", Json::number(j.mem_hold_gb));
        o.set("mem_hold_epoch", Json::number((double)time(nullptr) - (now_seconds() - j.mem_hold_t)));
        o.set("mem_hold_base_gb", Json::number(j.mem_hold_base_gb));
    }
    Json watch = Json::array();
    for (const Watch &w : j.watch) {
        Json x = Json::object();
        x.set("contains", Json::string(w.contains));
        x.set("action", Json::string(w.action));
        x.set("fired", Json::boolean(w.fired));
        watch.push(x);
    }
    o.set("watch", watch);
    if (j.meta.type == Json::Object) o.set("meta", j.meta);
    if (!j.submit_key.empty()) o.set("submit_key", Json::string(j.submit_key));
    if (!j.on_reboot.empty()) o.set("on_reboot", Json::string(j.on_reboot));
    o.set("submitted", Json::string(j.submitted));
    o.set("started", Json::string(j.started));
    o.set("ended", Json::string(j.ended));
    o.set("exit_code", Json::number((double)j.exit_code));
    o.set("gpu_assigned", Json::string(j.gpu_assigned));
    o.set("mem_now_gb", Json::number(j.mem_now_gb));
    o.set("mem_peak_gb", Json::number(j.mem_peak_gb));
    o.set("cpu_s", Json::number(j.cpu_s));
    o.set("memory_limit_hit", Json::boolean(j.memory_limit_hit));
    o.set("mem_limit_gb", Json::number(j.mem_limit_gb));
    o.set("memory_history_key", Json::string(j.memory_history_key));
    if (j.memory_prediction.type == Json::Object) o.set("memory_prediction", j.memory_prediction);
    if (!j.claim_changes.empty()) {
        Json changes = Json::array();
        for (const ClaimChange &c : j.claim_changes) {
            Json x = Json::object();
            x.set("time", Json::string(c.time));
            x.set("by", Json::string(c.by));
            x.set("reason", Json::string(c.reason));
            x.set("state", Json::string(c.state));
            x.set("attempt", Json::number(c.attempt));
            x.set("from_gb", Json::number(c.from_gb));
            x.set("to_gb", Json::number(c.to_gb));
            x.set("cap_gb", Json::number(c.cap_gb));
            changes.push(x);
        }
        o.set("claim_changes", changes);
    }
    o.set("job_name", Json::string(j.job_name));
    o.set("log_path", Json::string(j.log_path));
    o.set("exit_path", Json::string(j.exit_path));
    o.set("log_offset", Json::number((double)j.log_offset));
    if (j.external_pid) {
        o.set("pid", Json::number(j.external_pid));
        o.set("external_created", Json::string(std::to_string(j.external_created)));   /* FILETIME: beyond 2^53 */
    }
    if (j.shim_pid) {
        o.set("shim_pid", Json::number(j.shim_pid));
        o.set("shim_created", Json::string(std::to_string(j.shim_created)));
    }
    if (j.state == "running" || j.state == "stopping")
        o.set("supervision", Json::string(j.external_pid ? "external process" : j.shim_tracked ? "shim process" : "job object"));
    o.set("stage", Json::string(j.stage));
    o.set("status", Json::string(j.status_text));
    o.set("progress", Json::number(j.progress));
    o.set("status_time", Json::string(j.status_time));
    o.set("last_line", Json::string(j.last_line));
    o.set("last_line_time", Json::string(j.last_line_time));
    Json stages = Json::array();
    for (const JobStage &s : j.stages) {
        Json x = Json::object();
        x.set("name", Json::string(s.name));
        x.set("started", Json::string(s.started));
        x.set("ended", Json::string(s.ended));
        x.set("text", Json::string(s.text));
        stages.push(x);
    }
    o.set("stages", stages);
    o.set("attempt", Json::number(j.attempt));
    if (!j.attempts.empty()) {
        Json at = Json::array();
        for (const JobAttempt &a : j.attempts) {
            Json x = Json::object();
            x.set("attempt", Json::number(a.attempt));
            x.set("state", Json::string(a.state));
            x.set("reason", Json::string(a.reason));
            x.set("started", Json::string(a.started));
            x.set("ended", Json::string(a.ended));
            x.set("exit_code", Json::number((double)a.exit_code));
            x.set("mem_peak_gb", Json::number(a.mem_peak_gb));
            x.set("memory_key", Json::string(a.memory_key));
            x.set("mem_limit_gb", Json::number(a.mem_limit_gb));
            x.set("memory_limit_hit", Json::boolean(a.memory_limit_hit));
            if (!a.machine.empty()) x.set("machine", Json::string(a.machine));
            at.push(x);
        }
        o.set("attempts", at);
    }
    if (j.reboot_interruptions) o.set("reboot_interruptions", Json::number(j.reboot_interruptions));
    if (j.cancel_requested) o.set("cancel_requested", Json::boolean(true));
    o.set("rev", Json::number((double)j.rev));
    return o;
}

/* a spec's fields (stored: a record, which may lack a command when it was rebuilt from the journal) */
static const char *read_common(const Json &s, Job &j, bool stored)
{
    if (s.type != Json::Object) return "a job is a JSON object";
    j.external_pid = (uint32_t)s.i64("pid", 0);
    const Json *argv = s.get("argv");
    j.argv.clear();
    if (argv && argv->type == Json::Array && !argv->a.empty()) {
        for (const Json &x : argv->a) { if (x.type != Json::String || x.s.empty()) return "argv must hold non-empty strings"; j.argv.push_back(x.s); }
    } else if (!j.external_pid && !stored) {
        return "argv must be a non-empty array of strings (or give an external pid)";
    }
    j.name = s.str("name");
    if (j.name.empty() && !j.argv.empty()) {
        std::string p = j.argv[0];
        size_t slash = p.find_last_of("\\/");
        j.name = slash == std::string::npos ? p : p.substr(slash + 1);
    }
    if (j.name.empty()) j.name = j.external_pid ? "external pid " + std::to_string(j.external_pid) : "job";
    j.owner = s.str("owner", "unknown");
    j.cwd = s.str("cwd");
    j.env.clear();
    if (const Json *env = s.get("env")) {
        if (env->type != Json::Object) return "env must be an object of strings";
        for (const auto &kv : env->o) { if (kv.second.type != Json::String) return "env values must be strings"; j.env.push_back({kv.first, kv.second.s}); }
    }
    const Json *res = s.get("resources");
    Json none = Json::object();
    if (!res) res = &none;
    if (res->type != Json::Object) return "resources must be an object";
    j.mem_gb = res->num("mem_gb", 1);
    if (const Json *m = res->get("mem_gb")) if (m->type != Json::Number) return "resources.mem_gb must be a number";
    j.mem_requested_gb = stored ? res->num("mem_requested_gb", j.mem_gb) : j.mem_gb;
    if (const char *e = memory_policy_read(*res, j.memory)) return e;
    if (j.memory.mode == "auto" && j.external_pid) return "an adopted process cannot use automatic memory admission";
    if (j.memory.mode == "auto" && !res->get("mem_gb")) return "automatic memory needs resources.mem_gb as its cold-start fallback";
    j.threads = (int)res->i64("threads", 1);
    j.gpu = res->str("gpu", "none");
    j.gpu_fallback = res->flag("gpu_fallback", false);
    j.gpu_wait_s = res->num("gpu_wait_s", 120);
    if (const Json *v = res->get("gpu_fallback")) if (v->type != Json::Bool) return "resources.gpu_fallback must be a boolean";
    if (const Json *v = res->get("gpu_wait_s")) if (v->type != Json::Number) return "resources.gpu_wait_s must be a number";
    if (!std::isfinite(j.gpu_wait_s) || j.gpu_wait_s < 0) return "resources.gpu_wait_s must be finite and nonnegative";
    if (j.gpu_fallback && j.gpu == "none") return "resources.gpu_fallback requires a preferred GPU";
    j.gpu_lock = res->flag("gpu_lock", false);
    j.slots.clear();
    if (const Json *sl = res->get("slots")) for (const Json &x : sl->a) if (x.type == Json::String) j.slots.push_back(x.s);
    if (!(j.mem_gb > 0) || !std::isfinite(j.mem_gb) || j.mem_gb > 1048576 ||
        !(j.mem_requested_gb > 0) || !std::isfinite(j.mem_requested_gb) || j.mem_requested_gb > 1048576)
        return "resources.mem_gb must be finite and in (0, 1048576]";
    if (j.threads < 1 || j.threads > 4096) return "resources.threads must be in [1, 4096]";
    j.mem_cap = s.flag("mem_cap", true);
    j.priority = (int)s.i64("priority", 0);
    j.preemptible = s.flag("preemptible", false);
    if (j.preemptible && j.external_pid) return "an adopted process cannot be preemptible: the orchestrator cannot requeue it";
    /* a job on another machine (2026-10-12): admitted by its machine's slot alone, so its local footprint must be its
     * controller's -- a fixed, small, hard-capped claim and no card here */
    if (const Json *mc = res->get("machine")) if (mc->type != Json::String) return "resources.machine must be a machine's name (configs\\machines.json)";
    j.machine = res->str("machine");
    if (!j.machine.empty()) {
        if (j.external_pid) return "an adopted process runs on this machine: resources.machine is for a job whose command runs on another one";
        if (j.gpu != "none") return "a job on another machine takes no card here: leave resources.gpu out (its machine's slot keeps its cards)";
        if (j.memory.mode == "auto") return "a job on another machine has a fixed local claim, its controller's: no automatic memory";
        if (j.mem_gb > kMachineClaimMaxGb || j.mem_requested_gb > kMachineClaimMaxGb)
            return "a job on another machine claims only its controller's memory here: resources.mem_gb at most 2";
        if (!j.mem_cap) return "a job on another machine keeps its hard memory cap here: its claim is admitted without waiting";
    }
    /* a job that may ALSO run on another machine (2026-11-03): its code reads ORCH_MACHINE and does its work there when
     * admission places it there (Config::offload_machines); its claim here meanwhile is offload_mem_gb */
    if (const Json *of = res->get("offload")) if (of->type != Json::Bool) return "resources.offload must be a boolean";
    j.offload = res->flag("offload", false);
    if (const Json *om = res->get("offload_mem_gb")) if (om->type != Json::Number) return "resources.offload_mem_gb must be a number";
    j.offload_mem_gb = res->num("offload_mem_gb", kOffloadClaimDefaultGb);
    if (j.offload) {
        if (j.external_pid) return "an adopted process cannot be offloaded: it already runs here";
        if (!j.machine.empty()) return "resources.offload is for a job that may run here OR on another machine; this one names its machine";
        if (!(j.offload_mem_gb > 0) || !std::isfinite(j.offload_mem_gb) || j.offload_mem_gb > kOffloadClaimMaxGb)
            return "resources.offload_mem_gb (its claim here while it runs on another machine) must be in (0, 64]";
    }
    if (const Json *gm = res->get("gpu_mem_gb")) if (gm->type != Json::Number) return "resources.gpu_mem_gb must be a number";
    j.gpu_mem_gb = res->num("gpu_mem_gb", 0);
    if (!(j.gpu_mem_gb >= 0) || !std::isfinite(j.gpu_mem_gb) || j.gpu_mem_gb > 4096)
        return "resources.gpu_mem_gb (the card memory the job needs) must be in [0, 4096]";
    j.portable = false;
    j.place_inputs.clear(); j.place_outputs.clear(); j.place_exact.clear(); j.place_engines.clear(); j.place_python.clear();
    if (const Json *pl = s.get("place")) {
        /* step 1 of the capacity plan: the files a PORTABLE job reads and writes; the orchestrator decides where it runs */
        if (pl->type != Json::Object) return "place is an object: {inputs, outputs, exact, python, engines}";
        auto strings = [&](const char *key, std::vector<std::string> &out) -> const char * {
            const Json *a = pl->get(key);
            if (!a) return nullptr;
            if (a->type != Json::Array) return "place.inputs, outputs, exact and engines are arrays of non-empty strings";
            for (const Json &x : a->a) {
                if (x.type != Json::String || x.s.empty()) return "place.inputs, outputs, exact and engines are arrays of non-empty strings";
                out.push_back(x.s);
            }
            return nullptr;
        };
        if (const char *e = strings("inputs", j.place_inputs)) return e;
        if (const char *e = strings("outputs", j.place_outputs)) return e;
        if (const char *e = strings("exact", j.place_exact)) return e;
        if (const char *e = strings("engines", j.place_engines)) return e;
        if (const Json *py = pl->get("python")) {
            if (py->type != Json::String) return "place.python is a venv key of configs\\machines.json \"pythons\"";
            j.place_python = py->s;
        }
        if (j.external_pid) return "an adopted process cannot be portable: it already runs here";
        if (!j.machine.empty()) return "place is for a job the orchestrator may run anywhere; this one names its machine";
        j.portable = true;
    }
    if (stored) {
        j.placed = s.str("placed");
        j.placed_slot = s.str("placed_slot");
        j.placed_local_gb = s.num("placed_local_gb", 0);
        j.placed_stop = s.str("placed_stop");
        j.placement = s.str("placement");
        j.place_refused.clear();
        if (const Json *pr = s.get("place_refused"))
            if (pr->type == Json::Array) for (const Json &x : pr->a) if (x.type == Json::String) j.place_refused.push_back(x.s);
    }
    j.after.clear();
    if (const Json *after = s.get("after")) for (const Json &x : after->a) if (x.type == Json::Number) j.after.push_back((int64_t)std::llround(x.n));
    j.after_ended.clear();
    if (const Json *ae = s.get("after_ended")) {
        if (ae->type != Json::Array) return "after_ended is an array of job ids";
        for (const Json &x : ae->a) {
            if (x.type != Json::Number || !(x.n >= 1)) return "after_ended is an array of job ids";
            j.after_ended.push_back((int64_t)std::llround(x.n));
        }
    }
    j.tags.clear();
    if (const Json *tags = s.get("tags")) for (const Json &x : tags->a) if (x.type == Json::String) j.tags.push_back(x.s);
    j.stop_file = s.str("stop_file");
    j.timeout_s = s.num("timeout_s", 0);
    j.watch.clear();
    if (const Json *w = s.get("watch")) {
        for (const Json &x : w->a) {
            Watch wt;
            wt.contains = x.str("contains");
            wt.action = x.str("action", "note");
            wt.fired = x.flag("fired", false);
            if (wt.contains.empty()) return "a watch needs a non-empty 'contains'";
            if (wt.action != "note" && wt.action != "stop" && wt.action != "kill_ok" && wt.action != "kill_fail")
                return "a watch action is one of note, stop, kill_ok, kill_fail";
            if (wt.action == "stop" && j.stop_file.empty()) return "a 'stop' watch needs the job's stop_file";
            j.watch.push_back(wt);
        }
    }
    j.meta = Json();
    if (const Json *m = s.get("meta")) j.meta = *m;
    j.submit_key = s.str("submit_key");
    if (j.submit_key.size() > 256) return "submit_key is at most 256 characters";
    j.on_reboot = s.str("on_reboot");
    if (!j.on_reboot.empty() && j.on_reboot != "interrupt" && j.on_reboot != "requeue") return "on_reboot is interrupt or requeue";
    if (j.external_pid) j.log_path = s.str("log");       /* an adopted job's own log, followed for its status */
    return nullptr;
}

const char *job_from_spec(const Json &spec, Job &j)
{
    j = Job();
    return read_common(spec, j, false);
}

const char *job_from_json(const Json &js, Job &j)
{
    j = Job();
    if (const char *e = read_common(js, j, true)) return e;
    j.id = js.i64("id");
    j.state = js.str("state", "queued");
    j.reason = js.str("reason");
    j.submitted = js.str("submitted");
    j.started = js.str("started");
    j.ended = js.str("ended");
    j.exit_code = js.i64("exit_code", -1);
    j.gpu_assigned = js.str("gpu_assigned");
    j.preempted_by = js.i64("preempted_by", 0);
    j.mem_now_gb = js.num("mem_now_gb");
    j.mem_peak_gb = js.num("mem_peak_gb");
    j.cpu_s = js.num("cpu_s");
    j.cpu_peak = js.num("cpu_peak_cores", -1);
    j.backfilled = js.flag("backfilled");
    if (js.get("mem_hold_gb") && js.get("mem_hold_epoch")) {
        j.mem_hold_gb = js.num("mem_hold_gb");
        j.mem_hold_t = now_seconds() - std::max(0.0, (double)time(nullptr) - js.num("mem_hold_epoch"));
        j.mem_hold_base_gb = js.num("mem_hold_base_gb", j.mem_now_gb);
    }
    j.memory_limit_hit = js.flag("memory_limit_hit");
    j.mem_limit_gb = js.num("mem_limit_gb");
    j.memory_history_key = js.str("memory_history_key");
    if (const Json *m = js.get("memory_prediction")) j.memory_prediction = *m;
    if (const Json *cc = js.get("claim_changes"))
        if (cc->type == Json::Array)
            for (const Json &x : cc->a) {
                ClaimChange c;
                c.time = x.str("time");
                c.by = x.str("by");
                c.reason = x.str("reason");
                c.state = x.str("state");
                c.attempt = (int)x.i64("attempt", 1);
                c.from_gb = x.num("from_gb");
                c.to_gb = x.num("to_gb");
                c.cap_gb = x.num("cap_gb");
                j.claim_changes.push_back(c);
            }
    j.job_name = js.str("job_name");
    j.log_path = js.str("log_path");
    j.exit_path = js.str("exit_path");
    j.log_offset = (uint64_t)js.i64("log_offset");
    j.external_created = std::strtoull(js.str("external_created", "0").c_str(), nullptr, 10);
    j.shim_pid = (uint32_t)js.i64("shim_pid", 0);
    j.shim_created = std::strtoull(js.str("shim_created", "0").c_str(), nullptr, 10);
    j.stage = js.str("stage");
    j.status_text = js.str("status");
    j.progress = js.num("progress", -1);
    j.status_time = js.str("status_time");
    j.last_line = js.str("last_line");
    j.last_line_time = js.str("last_line_time");
    if (const Json *st = js.get("stages"))
        for (const Json &x : st->a) j.stages.push_back({x.str("name"), x.str("started"), x.str("ended"), x.str("text")});
    j.attempt = std::max(1, (int)js.i64("attempt", 1));
    if (const Json *at = js.get("attempts"))
        for (const Json &x : at->a) {
            JobAttempt a;
            a.attempt = (int)x.i64("attempt", 1);
            a.state = x.str("state");
            a.reason = x.str("reason");
            a.started = x.str("started");
            a.ended = x.str("ended");
            a.exit_code = x.i64("exit_code", -1);
            a.mem_peak_gb = x.num("mem_peak_gb");
            a.memory_key = x.str("memory_key");
            a.mem_limit_gb = x.num("mem_limit_gb");
            a.memory_limit_hit = x.flag("memory_limit_hit");
            a.machine = x.str("machine");
            j.attempts.push_back(a);
        }
    j.reboot_interruptions = (int)js.i64("reboot_interruptions", 0);
    j.cancel_requested = js.flag("cancel_requested");
    j.rev = js.i64("rev", 0);
    return j.id > 0 ? nullptr : "a stored job needs an id";
}

bool state_active(const std::string &s) { return s == "starting" || s == "running" || s == "stopping"; }
bool state_final(const std::string &s) { return s == "succeeded" || s == "failed" || s == "cancelled" || s == "blocked"; }
bool state_undecided(const std::string &s) { return s == "lost" || s == "interrupted"; }
bool state_ended(const std::string &s) { return state_final(s) || state_undecided(s); }

DepState job_dependencies(const Job &j, const std::function<const Job *(int64_t)> &find,
                          const std::function<std::string(int64_t)> &archived, int64_t next_id, std::string &why)
{
    why.clear();
    bool ok = true;
    std::string undecided, ended_wait;
    for (int64_t a : j.after) {
        const Job *d = find(a);
        if (!d) {
            /* archived: its record says how it ended (only ended records are archived; ids are never reused) */
            std::string s = a >= 1 && a < next_id && archived ? archived(a) : std::string();
            if (s == "succeeded") continue;
            if (state_final(s)) { why = "dependency " + std::to_string(a) + " " + s + " (archived)"; return DepState::blocked; }
            why = "dependency " + std::to_string(a) + " is unknown";
            return DepState::blocked;
        }
        const std::string &s = d->state;
        if (s == "succeeded") continue;
        if (state_final(s)) { why = "dependency " + std::to_string(a) + " " + s; return DepState::blocked; }
        /* lost or interrupted: not a failure yet; requeue or cancel decides, and this job waits for it */
        if (state_undecided(s) && undecided.empty())
            undecided = "waiting for dependency " + std::to_string(a) + " (" + s + " -- requeue or cancel it)";
        ok = false;
    }
    bool after_pending = !ok;
    for (int64_t a : j.after_ended) {                       /* any outcome will do: it only has to have ended */
        const Job *d = find(a);
        if (!d && a >= 1 && a < next_id) continue;          /* archived: it ended (only ended records are archived) */
        if (!d) { why = "dependency " + std::to_string(a) + " is unknown"; return DepState::blocked; }
        if (state_ended(d->state)) continue;
        if (ended_wait.empty()) ended_wait = "waiting for dependencies (job " + std::to_string(a) + " to end)";
        ok = false;
    }
    if (ok) return DepState::ready;
    why = !undecided.empty() ? undecided : after_pending ? std::string("waiting for dependencies") : ended_wait;
    return DepState::waiting;
}

void note_ready(Job &j, bool admitting, double now_epoch)
{
    if (!admitting) j.ready_since = 0;
    else if (j.ready_since <= 0) j.ready_since = now_epoch;
}

/* Explicit keys group comparable input sizes/versions across submissions. Without
 * one, only the exact command/environment/resource shape shares history. In
 * particular we never group every Python script, bottom-up box or GPU job. */
static std::string memory_identity(const Job &j)
{
    if (j.external_pid || j.argv.empty()) return "";
    if (!j.memory.key.empty()) return "workload:" + j.memory.key;
    Json identity = Json::object();
    identity.set("argv", str_array(j.argv));
    identity.set("cwd", Json::string(j.cwd));
    identity.set("threads", Json::number(j.threads));
    identity.set("gpu", Json::string(j.gpu));
    Json env = Json::object();
    std::map<std::string, std::string> sorted(j.env.begin(), j.env.end());
    for (const auto &kv : sorted) env.set(kv.first, Json::string(kv.second));
    identity.set("env", env);
    uint64_t hash = 14695981039346656037ull;
    for (unsigned char ch : identity.dump()) { hash ^= ch; hash *= 1099511628211ull; }
    char key[32];
    std::snprintf(key, sizeof key, "exact-v1-%016llx", (unsigned long long)hash);
    return key;
}

Json Orchestrator::predict_memory(const Job &j) const
{
    std::string key = memory_identity(j);
    auto it = memory_samples_.find(key);
    static const std::vector<MemorySample> empty;
    Json p = memory_predict(it == memory_samples_.end() ? empty : it->second, j.memory,
                            cfg_.memory_prediction, j.mem_requested_gb, (double)time(nullptr));
    p.set("key", Json::string(key));
    p.set("effective_gb", Json::number(j.mem_gb));
    p.set("applies", Json::string(j.memory.mode == "auto" && !state_active(j.state) && !state_ended(j.state)
                                 ? "next admission" : "recommendation only"));
    return p;
}

void Orchestrator::refresh_memory(bool force)
{
    double now = now_seconds(), epoch = (double)time(nullptr);
    if (!force && !memory_dirty_ && now - memory_refreshed_ < 30) return;
    memory_samples_.clear();
    auto add = [&](const std::string &key, const std::string &ended, double peak,
                   bool complete, bool oom, double cap, bool live) {
        if (key.empty()) return;
        double at = live ? epoch : iso_epoch(ended);
        if (at <= 0 || at < epoch - cfg_.memory_prediction.window_s - cfg_.memory_prediction.stabilization_s) return;
        memory_samples_[key].push_back({at, peak, complete, oom, cap});
    };
    for (auto &kv : jobs_) {
        Job &j = kv.second;
        if (j.memory_history_key.empty()) j.memory_history_key = memory_identity(j);
        for (const JobAttempt &a : j.attempts)
            add(a.memory_key, a.ended, a.mem_peak_gb, a.state == "succeeded" && a.exit_code == 0 && a.reason == "exit 0",
                a.memory_limit_hit, a.mem_limit_gb, false);
        if (!j.started.empty())
            add(j.memory_history_key, j.ended, j.mem_peak_gb, j.state == "succeeded" && j.exit_code == 0 && j.reason == "exit 0",
                j.memory_limit_hit, j.mem_limit_gb > 0 ? j.mem_limit_gb : j.mem_gb, state_active(j.state));
    }
    std::map<std::string, Json> predictions;
    for (auto &kv : jobs_) {
        Job &j = kv.second;
        Json query = Json::object();
        memory_policy_write(query, j.memory);
        query.set("identity", Json::string(memory_identity(j)));
        query.set("fallback", Json::number(j.mem_requested_gb));
        auto cached = predictions.find(query.dump());
        if (cached == predictions.end()) cached = predictions.emplace(query.dump(), predict_memory(j)).first;
        j.memory_prediction = cached->second;
        j.memory_prediction.set("effective_gb", Json::number(j.mem_gb));
        j.memory_prediction.set("applies", Json::string(j.memory.mode == "auto" && (j.state == "queued" || j.state == "held")
                                                       ? "next admission" : "recommendation only"));
        // A launch freezes both reservation and hard cap for the whole attempt.
        // In particular, fl_sweep must never be cancelled/requeued by prediction.
        if (j.memory.mode == "auto" && (j.state == "queued" || j.state == "held")) {
            double claim = j.memory_prediction.num("recommended_gb", j.mem_requested_gb);
            if (j.mem_gb != claim) {
                j.mem_gb = claim;
                j.memory_prediction.set("effective_gb", Json::number(claim));
                persist(j);
            }
        }
    }
    refresh_cpu_autopilot(true);
    memory_dirty_ = false;
    memory_refreshed_ = now;
    snap_dirty_ = true;
}

/* the CPU autopilot (Config::cpu_autopilot). rebuild (at the memory autopilot's cadence): each key's complete runs
 * (job_cpu_fraction, oldest first). Then (every pass, before admission, so a job submitted since gets its request at once)
 * each waiting job's request */
void Orchestrator::refresh_cpu_autopilot(bool rebuild)
{
    bool on = cfg_.cpu_autopilot && cfg_.cpu_admission == "measured";
    if (rebuild) {
        cpu_fractions_.clear();
        std::vector<std::pair<double, std::pair<std::string, double>>> runs;
        if (on) for (auto &kv : jobs_) {
            Job &j = kv.second;
            if (!job_run_machine(j).empty()) continue;      /* a run on another machine (offloaded too): not this box's CPU */
            if (j.cpu_key.empty()) j.cpu_key = job_cpu_key(j);
            double f = job_cpu_fraction(j, cfg_);
            if (f >= 0) runs.push_back({iso_epoch(j.ended), {j.cpu_key, f}});
        }
        std::sort(runs.begin(), runs.end(), [](const std::pair<double, std::pair<std::string, double>> &x,
                                               const std::pair<double, std::pair<std::string, double>> &y) { return x.first < y.first; });
        for (const auto &r : runs) cpu_fractions_[r.second.first].push_back(r.second.second);
        /* run times per job kind and machine (2026-11-03, step 0 of "who has the capacity?"): every successful run, here or
         * on another machine (offloaded too: its time includes the transfers), oldest first, the newest 20 kept */
        run_history_.clear();
        std::vector<std::pair<double, std::pair<std::string, std::pair<std::string, double>>>> timed;
        for (auto &kv : jobs_) {
            Job &j = kv.second;
            if (j.state != "succeeded" || j.exit_code != 0 || j.external_pid) continue;
            double t0 = iso_epoch(j.started), t1 = iso_epoch(j.ended);
            if (!(t0 > 0) || !(t1 >= t0)) continue;
            if (j.cpu_key.empty()) j.cpu_key = job_cpu_key(j);
            timed.push_back({t1, {j.cpu_key, {job_run_machine(j), t1 - t0}}});
        }
        std::sort(timed.begin(), timed.end(), [](const auto &x, const auto &y) { return x.first < y.first; });
        for (const auto &r : timed) {
            std::vector<double> &v = run_history_[r.second.first][r.second.second.first];
            v.push_back(r.second.second.second);
            if (v.size() > 20) v.erase(v.begin());
        }
        machine_speed_ = machine_speed_factors(run_history_, cfg_.place_speed_min_kinds);
    }
    /* placement by speed (step 2): each waiting offloaded or portable job's run estimates, refreshed every pass */
    for (auto &kv : jobs_) {
        Job &j = kv.second;
        if ((j.state != "queued" && j.state != "held") || !(j.offload || j.portable)) { j.run_est_s.clear(); continue; }
        if (j.cpu_key.empty()) j.cpu_key = job_cpu_key(j);
        j.run_est_s = run_estimates_for(run_history_, j.cpu_key, cfg_.offload_machines, machine_speed_);
    }
    for (auto &kv : jobs_) {
        Job &j = kv.second;
        if (!on || !j.machine.empty()) { j.cpu_request = 0; j.cpu_learned_runs = 0; j.cpu_learned_fraction = -1; continue; }
        if (j.state != "queued" && j.state != "held") continue;
        if (j.cpu_key.empty()) j.cpu_key = job_cpu_key(j);
        auto it = cpu_fractions_.find(j.cpu_key);
        double p90 = -1;
        j.cpu_request = it == cpu_fractions_.end() ? 0 : cpu_learned_request(it->second, j.threads, cfg_, &p90);
        j.cpu_learned_runs = it == cpu_fractions_.end() ? 0 : (int)it->second.size();
        j.cpu_learned_fraction = p90;
    }
}

/* the part of a reason that says what a job waits for, without the numbers that move every tick */
static std::string reason_kind(const std::string &r)
{
    size_t c = r.find(':');
    return c == std::string::npos ? r : r.substr(0, c);
}

/* ---- admission ---------------------------------------------------------------- */

bool job_locks_gpu(const Job &j, const Config &cfg)
{
    if (j.gpu == "none") return false;
    return j.gpu_lock || std::find(cfg.gpu_lock_owners.begin(), cfg.gpu_lock_owners.end(), j.owner) != cfg.gpu_lock_owners.end();
}

std::vector<std::string> job_run_slots(const Job &j)
{
    std::vector<std::string> s = j.slots;
    if (!j.placed_slot.empty() && std::find(s.begin(), s.end(), j.placed_slot) == s.end()) s.push_back(j.placed_slot);
    return s;
}

bool job_interactive(const Job &j, const Config &cfg)
{
    return std::find(cfg.interactive_owners.begin(), cfg.interactive_owners.end(), j.owner) != cfg.interactive_owners.end();
}

/* a slot's places for a job: its capacity (an unconfigured slot has 1), and for an interactive job the slot's extra
 * places on top (Config::slot_interactive_extra) */
static int slot_places(const Config &cfg, const std::string &slot, const Job &j)
{
    auto it = cfg.slots.find(slot);
    int cap = it == cfg.slots.end() ? 1 : it->second;
    if (job_interactive(j, cfg)) {
        auto x = cfg.slot_interactive_extra.find(slot);
        if (x != cfg.slot_interactive_extra.end()) cap += x->second;
    }
    return cap;
}

double job_counted_threads(const Job &j, const Config &cfg, double now, bool envelope_open)
{
    if (!job_run_machine(j).empty()) return 0;             /* a job on another machine (offloaded too) uses that machine's threads */
    bool warming = !j.warm && (j.started_at <= 0 || now - j.started_at < cfg.cpu_warmup_s);
    bool measured_here = j.envelope == 1 || cfg.cpu_outside == "measured";
    if (cfg.cpu_admission != "measured" || !envelope_open || !measured_here) return j.threads;
    if (j.state == "starting" || warming || j.cpu_p90 < 0 || j.cpu_cores < 0) {
        int start = j.admitted_threads > 0 ? std::min(j.threads, j.admitted_threads) : j.threads;   /* what admission counted */
        if (j.cpu_cores >= 0) start = std::max(start, std::min(j.threads, (int)std::ceil(j.cpu_cores * (1 + cfg.cpu_margin) - 1e-9)));
        return start;
    }
    double cores = std::max(j.cpu_p90, j.cpu_cores) * (1 + cfg.cpu_margin);
    return std::max(cfg.cpu_floor, std::min((double)j.threads, cores));      /* fractional: usage_now rounds the sum */
}

double job_mem_hold(const Job &j, const Config &cfg, double now)
{
    if (j.mem_hold_gb < 0) return std::max(j.mem_now_gb, j.mem_peak_gb);         /* not sampled yet: its lifetime peak */
    double excess = std::max(0.0, j.mem_hold_gb - j.mem_hold_base_gb);           /* over the commit when it was set */
    double dt = std::max(0.0, now - j.mem_hold_t);
    double decayed = j.mem_hold_base_gb + (cfg.mem_decay_s > 0 ? excess * std::exp(-dt / cfg.mem_decay_s) : 0.0);
    return std::max(j.mem_now_gb, decayed);
}

void job_mem_sample(Job &j, const Config &cfg, double now, double peak_since_gb)
{
    double h = j.mem_hold_gb < 0 ? std::max(j.mem_now_gb, peak_since_gb) : job_mem_hold(j, cfg, now);
    j.mem_hold_gb = std::max(h, peak_since_gb);
    j.mem_hold_base_gb = j.mem_now_gb;
    j.mem_hold_t = now;
}

bool mem_valve_open(double commit_free_gb, const Config &cfg)
{
    return cfg.mem_admission == "measured" && commit_free_gb < 2 * cfg.memory_reserve_gb;
}

double job_counted_mem_gb(const Job &j, const Config &cfg, double now)
{
    bool warming = !j.warm && (j.started_at <= 0 || now - j.started_at < cfg.mem_warmup_s);
    bool capped_claim = j.mem_cap && cfg.mem_capped_claims;   /* (2026-11-02) a hard cap bounds growth; it is not usage */
    if (cfg.mem_admission != "measured" || !job_run_machine(j).empty() || capped_claim || j.state == "starting" || warming) return j.mem_gb;
    double hold = job_mem_hold(j, cfg, now);
    double expected = std::max(hold * (1 + cfg.mem_margin), j.mem_now_gb * (1 + cfg.mem_margin) + cfg.mem_pad_gb);
    /* a key with history keeps its learned peak, whatever its memory mode (a manual 0490B inventory at 6 GB now peaked at
     * 85 GB before), while the run is below it: the autopilot's recommendation once it is ready, only ever raising what
     * is held back. A run that has reached its learned peak (to within mem_margin) is held by its hold from then on. */
    if (j.memory_prediction.flag("ready")) {
        double rec = j.memory_prediction.num("recommended_gb");
        double learned = j.memory_prediction.get("raw_gb") ? std::max(j.memory_prediction.num("raw_gb"), j.memory_prediction.num("lower_bound_gb"))
                                                           : rec / (1 + cfg.mem_margin);
        if (j.mem_peak_gb < learned * (1 - cfg.mem_margin)) expected = std::max(expected, rec);
    }
    return std::min(j.mem_gb, expected);
}

double job_mem_growth_gb(const Job &j, const Config &cfg, double now)
{
    if (cfg.mem_admission != "measured" || !job_run_machine(j).empty()) return 0;
    double target = j.mem_gb;                       /* how far it may grow: its claim (its hard cap is 10% above) ... */
    if (j.memory_prediction.flag("ready")) {        /* ... or its kind's learned peak, when that is lower (claims run ~3x peaks) */
        double rec = j.memory_prediction.num("recommended_gb");
        if (rec > 0) target = std::min(target, rec);
    }
    return std::max(0.0, target - job_counted_mem_gb(j, cfg, now));
}

void job_cpu_sample(Job &j, const Config &cfg, double now)
{
    auto &s = j.cpu_samples;
    if (!s.empty() && j.cpu_s + 1e-9 < s.back().second) s.clear();       /* a new run's counter (a requeue): start again */
    if (s.empty() || now - s.back().first >= cfg.cpu_sample_s) s.push_back({now, j.cpu_s});
    while (s.size() > 2 && now - s[1].first > cfg.cpu_window_s) s.pop_front();
    if (s.size() < 2) return;
    std::vector<double> rates;
    rates.reserve(s.size() - 1);
    for (size_t k = 1; k < s.size(); k++) {
        double dt = s[k].first - s[k - 1].first;
        if (dt > 0) rates.push_back(std::max(0.0, (s[k].second - s[k - 1].second) / dt));
    }
    if (rates.empty()) return;
    j.cpu_cores = rates.back();
    std::sort(rates.begin(), rates.end());
    j.cpu_p90 = rates[std::min(rates.size() - 1, (size_t)std::ceil(0.9 * (double)rates.size()) - 1)];
    j.cpu_peak = std::max(j.cpu_peak, j.cpu_p90);
}

std::string job_cpu_kind(const std::string &name, const std::string &owner)
{
    static const std::regex paren(R"(\([^)]*\))"), bracket(R"(\[[^\]]*\])"),
        box(R"(pherc\w+?_(c21|21cube|z\d+)\w*)", std::regex::ECMAScript | std::regex::icase), scroll(R"(PHerc\w+)"),
        band(R"((mesh_band|f0_band)_\S+)"), blk(R"(\b[bw]\d+(_w\d+)?\b)"), space(R"(\s+)");
    std::string n = std::regex_replace(name, paren, "");
    n = std::regex_replace(n, bracket, "");
    n = std::regex_replace(n, box, "<box>");
    n = std::regex_replace(n, scroll, "<scroll>");
    n = std::regex_replace(n, band, "$1");
    n = std::regex_replace(n, blk, "<blk>");
    std::string m;                                   /* numbers not after a letter -> '#' (no lookbehind in std::regex) */
    for (size_t i = 0; i < n.size();) {
        unsigned char c = (unsigned char)n[i];
        if (std::isdigit(c) && !(i > 0 && std::isalpha((unsigned char)n[i - 1]))) {
            while (i < n.size() && std::isdigit((unsigned char)n[i])) i++;
            m += '#';
        } else {
            m += n[i++];
        }
    }
    n = std::regex_replace(m, space, " ");
    size_t b = n.find_first_not_of(" :-"), e = n.find_last_not_of(" :-");
    n = b == std::string::npos ? std::string() : n.substr(b, e - b + 1);
    if (n.size() > 70) {
        size_t cut = 70;
        while (cut > 0 && ((unsigned char)n[cut] & 0xC0) == 0x80) cut--;
        n = n.substr(0, cut);
    }
    size_t colon = owner.find(':');
    std::string o = colon == std::string::npos ? owner : owner.substr(0, colon) + ":*";
    return o + " | " + n;
}

std::string job_cpu_key(const Job &j)
{
    if (!j.memory.key.empty()) return "workload:" + j.memory.key;
    return "kind:" + job_cpu_kind(j.name, j.owner);
}

double job_cpu_fraction(const Job &j, const Config &cfg)
{
    if (j.state != "succeeded" || j.exit_code != 0 || !job_run_machine(j).empty() || j.external_pid || j.threads <= 0) return -1;
    double t0 = iso_epoch(j.started), t1 = iso_epoch(j.ended);
    if (!(t0 > 0) || !(t1 >= t0)) return -1;
    double cores = j.cpu_peak;
    if (cores < 0) {
        /* a long run without a peak (an older engine's, or followed through its shim) is not a measurement */
        if (t1 - t0 > 3 * cfg.cpu_sample_s || !(j.cpu_s > 0)) return -1;
        cores = j.cpu_s / std::max(1.0, t1 - t0);
    }
    return std::max(0.0, cores) / (double)j.threads;
}

int cpu_learned_request(const std::vector<double> &fractions, int claim, const Config &cfg, double *p90_out)
{
    if (p90_out) *p90_out = -1;
    size_t take = std::min(fractions.size(), (size_t)std::max(1, cfg.cpu_autopilot_runs));
    if (claim <= 0 || take < (size_t)std::max(1, cfg.cpu_autopilot_min_runs)) return 0;
    std::vector<double> last(fractions.end() - (std::ptrdiff_t)take, fractions.end());
    std::sort(last.begin(), last.end());
    double p90 = last[std::min(last.size() - 1, (size_t)std::ceil(0.9 * (double)last.size()) - 1)];
    if (p90_out) *p90_out = p90;
    int request = (int)std::ceil((double)claim * p90 * (1 + cfg.cpu_margin) - 1e-9);
    return std::max(1, std::min(claim, request));
}

int slot_share_of(const Config &cfg, const std::string &slot, const Job &j)
{
    auto it = cfg.slot_shares.find(slot);
    if (it == cfg.slot_shares.end()) return -1;
    for (size_t k = 0; k < it->second.size(); k++) {
        const Config::SlotShare &s = it->second[k];
        if (!s.tag.empty() && std::find(j.tags.begin(), j.tags.end(), s.tag) != j.tags.end()) return (int)k;
        if (!s.owner_prefix.empty() && j.owner.compare(0, s.owner_prefix.size(), s.owner_prefix) == 0) return (int)k;
    }
    return -1;
}

/* the logical processors admission counts: the machine's, unless a selftest pinned them (Config::cores) */
static int admission_cores(const Config &cfg)
{
    return cfg.cores > 0 ? cfg.cores : sys_cores();
}

std::vector<Decision> plan_admission(const std::vector<const Job *> &ready_in, const Usage &usage, const Machine &m,
                                     const Config &cfg)
{
    std::vector<const Job *> ready = ready_in;
    std::sort(ready.begin(), ready.end(), [&cfg](const Job *a, const Job *b) {
        if (a->priority != b->priority) return a->priority > b->priority;
        bool la = job_locks_gpu(*a, cfg), lb = job_locks_gpu(*b, cfg);
        if (la != lb) return la;                   /* lock preference breaks ties within one priority tier */
        return a->id < b->id;
    });
    /* the low-memory valve: while the machine's free commit is under twice the reserve, running jobs hold back their
     * claims again, so nothing is admitted into memory they may still grow into */
    bool valve = mem_valve_open(m.commit_free_gb, cfg);
    /* the growth guard (Config::mem_growth_guard): room for the one running job that can still grow the most. Under the
     * valve every claim counts already, so nothing is added on top */
    double guard = cfg.mem_growth_guard && !valve ? std::max(0.0, usage.growth_guard_gb) : 0.0;
    double avail_mem = m.commit_free_gb - cfg.memory_reserve_gb -
                       (valve ? std::max(usage.claimed_uncommitted_gb, usage.claims_uncommitted_gb) : usage.claimed_uncommitted_gb) - guard;
    std::string guard_note;                       /* the memory-wait reasons say what the guard keeps, and for which job */
    if (guard > 0) {
        char g[160];
        std::snprintf(g, sizeof g, "; %.1f GB more is kept for running job %lld to grow into (growth guard)", guard,
                      (long long)usage.growth_guard_job);
        guard_note = g;
    }
    double machine_mem = m.commit_total_gb - cfg.memory_reserve_gb;
    int cpu_cap = std::max(1, (int)std::floor(m.cores * cfg.cpu_fraction));
    /* measured admission keeps headroom under the cap (the envelope throttles every job alike when real use reaches it);
     * no job needs more than the cap less the headroom, so the largest still starts on an idle machine */
    if (cfg.cpu_admission == "measured") cpu_cap = std::max(1, cpu_cap - std::max(0, cfg.cpu_headroom_threads));
    int avail_threads = cpu_cap - usage.threads;
    /* an idle card first (Config::gpu_first_max_gb): each card no job holds and no waiting lock job wants gets its NEXT
     * job, the first ready local job in this order that can use it and whose slots have room; a next job within the
     * bounds moves ahead of every other job (these, then the rest in the order above: priority, lock jobs breaking ties).
     * A next job over the bounds moves nothing, and the card stays its: no job behind it is promoted onto it. A card a
     * waiting lock job wants is nobody's next. */
    std::map<int64_t, std::string> first_for;
    if (cfg.gpu_first_max_gb > 0) {
        std::set<std::string> decided;            /* cards whose next job is known, or that a waiting lock job wants */
        for (const Job *j : ready)
            if (job_locks_gpu(*j, cfg))
                for (const Gpu &g : cfg.gpus) if (j->gpu == "any" || j->gpu == g.name) decided.insert(g.name);
        for (const Job *j : ready) {
            if (job_locks_gpu(*j, cfg) || !j->machine.empty() || j->gpu == "none") continue;
            bool room = true;
            for (const auto &s : j->slots) {
                auto used = usage.slots.find(s);
                if ((used == usage.slots.end() ? 0 : used->second) >= slot_places(cfg, s, *j)) room = false;
            }
            if (!room) continue;
            std::string card;
            for (const Gpu &g : cfg.gpus) {
                if (j->gpu != "any" && j->gpu != g.name) continue;
                auto b = usage.gpus_busy.find(g.name);
                if ((b != usage.gpus_busy.end() && b->second) || decided.count(g.name)) continue;
                card = g.name;
                break;
            }
            if (card.empty()) continue;
            decided.insert(card);
            int threads = std::min(j->cpu_request > 0 ? std::min(j->threads, j->cpu_request) : j->threads, cpu_cap);
            if (j->mem_gb <= cfg.gpu_first_max_gb && threads <= cfg.gpu_first_max_threads) first_for[j->id] = card;
        }
        if (!first_for.empty())
            std::stable_sort(ready.begin(), ready.end(), [&](const Job *a, const Job *b) {
                return first_for.count(a->id) > first_for.count(b->id);
            });
    }
    /* bounded backfill (Config::backfill_*): what is really free -- before the reservations of the jobs waiting ahead --
     * and what is left of the pool */
    double free_mem = avail_mem, pool_mem = cfg.backfill_pool_gb - usage.backfill_gb;
    int free_threads = avail_threads, pool_threads = cfg.backfill_pool_threads - usage.backfill_threads;
    std::map<std::string, int> slots = usage.slots;
    /* slot shares: the running jobs per share, and per slot the shares under theirs that have a ready job waiting */
    std::map<std::string, std::vector<int>> share_run;
    std::map<std::string, std::set<int>> under_waiting;
    for (const auto &kv : cfg.slot_shares) {
        std::vector<int> v(kv.second.size(), 0);
        auto u = usage.share_running.find(kv.first);
        if (u != usage.share_running.end()) for (size_t k = 0; k < v.size() && k < u->second.size(); k++) v[k] = u->second[k];
        share_run[kv.first] = v;
    }
    for (const Job *j : ready) {
        std::vector<std::string> wants = j->slots;        /* an offloaded job may also wait for its machines' slots */
        if (j->offload || j->portable)
            for (const std::string &name : cfg.offload_machines)
                if (const RemoteMachine *rm = machines_find(cfg.machines, name)) wants.push_back(rm->slot);
        for (const auto &s : wants) {
            int k = slot_share_of(cfg, s, *j);
            if (k >= 0 && share_run[s][(size_t)k] < cfg.slot_shares.at(s)[(size_t)k].share) under_waiting[s].insert(k);
        }
    }
    auto take_slots = [&](const Job *j) {
        for (const auto &s : j->slots) {
            slots[s]++;
            int k = slot_share_of(cfg, s, *j);
            if (k >= 0 && ++share_run[s][(size_t)k] >= cfg.slot_shares.at(s)[(size_t)k].share) under_waiting[s].erase(k);
        }
    };
    /* interactive work first (2026-11-03; the user: "they should continue to get priority over other non-interactive
     * jobs, even on the worker"): on a slot with interactive places, the interactive jobs of this pass that want it and are
     * not decided yet keep their places -- a non-interactive job takes one only while all of them still fit the
     * capacity plus the interactive places after it, whatever its numeric priority */
    auto interactive_wants = [&](const Job *j) {
        std::vector<std::string> w;
        for (const auto &s : j->slots) if (cfg.slot_interactive_extra.count(s)) w.push_back(s);
        if (j->offload || j->portable)
            for (const std::string &name : cfg.offload_machines) {
                const RemoteMachine *rm = machines_find(cfg.machines, name);
                if (rm && !usage.offload_blocked.count(name) && cfg.slot_interactive_extra.count(rm->slot) &&
                    std::find(w.begin(), w.end(), rm->slot) == w.end())
                    w.push_back(rm->slot);
            }
        return w;
    };
    std::map<std::string, int> interactive_ahead;
    if (!cfg.slot_interactive_extra.empty())
        for (const Job *j : ready)
            if (job_interactive(*j, cfg)) for (const auto &s : interactive_wants(j)) interactive_ahead[s]++;
    /* the interactive jobs still to be decided keep this many of slot s's places from a non-interactive job: how many
     * would no longer fit the capacity plus the interactive places if it took one now */
    auto kept_for_interactive = [&](const Job *j, const std::string &s) {
        if (job_interactive(*j, cfg)) return 0;
        auto ia = interactive_ahead.find(s);
        auto ex = cfg.slot_interactive_extra.find(s);
        if (ia == interactive_ahead.end() || ia->second <= 0 || ex == cfg.slot_interactive_extra.end()) return 0;
        auto it = cfg.slots.find(s);
        int cap = it == cfg.slots.end() ? 1 : it->second;
        return slots[s] + 1 + ia->second > cap + ex->second ? ia->second : 0;
    };
    std::map<std::string, bool> gpus = usage.gpus_busy;
    std::map<std::string, int64_t> reserved;      /* card -> the waiting lock job it is kept for */
    std::map<std::string, int64_t> holder;        /* card -> a job on it (running, or started in this pass): reasons name it */
    std::set<std::string> gpu_waiters;           /* a queued job ahead makes the holder's ETA insufficient */
    for (const auto &kv : usage.gpu_jobs) if (!kv.second.empty()) holder[kv.first] = kv.second.front();
    std::vector<Decision> out;
    std::map<int64_t, std::string> offload_notes;  /* an offloaded job no machine took: why, for its reason if it waits here */
    std::map<std::string, double> machine_gpu_left = usage.machine_gpu_free_gb;   /* probed card memory left in this pass */
    /* could this box start the job now -- a card for it, its threads and memory (step 2's speed rule) */
    auto local_now = [&](const Job *j) {
        int threads = std::min(j->cpu_request > 0 ? std::min(j->threads, j->cpu_request) : j->threads, cpu_cap);
        if (threads > avail_threads || j->mem_gb > avail_mem || (machine_mem > 0 && j->mem_gb > machine_mem)) return false;
        if (j->gpu == "none") return true;
        for (const Gpu &g : cfg.gpus) {
            if (j->gpu != "any" && j->gpu != g.name) continue;
            auto r = reserved.find(g.name);
            if (r != reserved.end() && r->second != j->id) continue;
            if (!gpus[g.name]) return true;
        }
        return false;
    };
    char buf[320];
    /* the waiting jobs that keep free memory / threads from the jobs behind them (strict priority), for the reasons */
    int64_t mem_holder = 0, cpu_holder = 0;
    double mem_holder_gb = 0;
    int cpu_holder_threads = 0, mem_holders = 0, cpu_holders = 0;
    std::string mem_holder_note, cpu_holder_note;  /* ", next on the idle <card>" when that job is its card's next job */
    for (const Job *j : ready) {
        Decision d;
        d.id = j->id;
        d.launch = false;
        bool locks = job_locks_gpu(*j, cfg);
        auto first = first_for.find(j->id);
        if (first != first_for.end()) d.first_for = first->second;
        if (job_interactive(*j, cfg))                     /* decided now: no longer ahead of the jobs after it */
            for (const auto &s : interactive_wants(j)) interactive_ahead[s]--;
        std::string waiting_slot;
        int over_share = -1, kept = 0;
        for (const auto &s : j->slots) {
            int cap = slot_places(cfg, s, *j);            /* an interactive job's extra places too */
            if (slots[s] >= cap) { waiting_slot = s; break; }
            if ((kept = kept_for_interactive(j, s)) > 0) { waiting_slot = s; break; }
            int k = slot_share_of(cfg, s, *j);
            if (k >= 0 && share_run[s][(size_t)k] >= cfg.slot_shares.at(s)[(size_t)k].share) {
                auto uw = under_waiting.find(s);
                if (uw != under_waiting.end() && !uw->second.empty()) {
                    waiting_slot = s;
                    over_share = cfg.slot_shares.at(s)[(size_t)k].share;
                    break;
                }
            }
        }
        if (!waiting_slot.empty()) {
            d.reason = "waiting for slot " + waiting_slot + (j->machine.empty() ? "" : " (machine " + j->machine + ")");
            if (over_share >= 0) d.reason += ": its share (" + std::to_string(over_share) + ") is in use while another share waits";
            else if (kept > 0) d.reason += ": its places are kept for " + std::to_string(kept) + " interactive job" + (kept == 1 ? "" : "s");
            out.push_back(d);
            continue;
        }
        /* an offloaded job (2026-11-03; Config::offload_machines): the first offload machine that takes it now -- neither
         * down nor switched off, its slot with a place for it (an interactive job's extra places too), its share not over
         * while another share waits -- runs it there, before here: the user wants the worker used for this work. Its claim
         * here is its controller's (offload_mem_gb): up to kMachineClaimMaxGb it is admitted without waiting for memory,
         * as a job on another machine; a larger one only where it fits what is available. No machine takes it: it may run
         * here like any local job, and if it waits, its reason says why no machine took it. */
        if (j->offload || j->portable) {
            std::string chosen, chosen_slot, note;
            for (const std::string &name : cfg.offload_machines) {
                const RemoteMachine *rm = machines_find(cfg.machines, name);
                std::string why;
                if (!rm) why = "not in configs\\machines.json";
                else if (j->portable && !j->place_engines.empty() && rm->bin_dir.empty())
                    why = "no bin_dir configured for its native tools";
                else if (j->portable && std::find(j->place_refused.begin(), j->place_refused.end(), name) != j->place_refused.end())
                    why = "its runner refused this job there before";
                else {
                    auto bl = usage.offload_blocked.find(name);
                    if (bl != usage.offload_blocked.end()) why = bl->second;
                    else if (slots[rm->slot] >= slot_places(cfg, rm->slot, *j)) why = "slot " + rm->slot + " is full";
                    else if (int kp = kept_for_interactive(j, rm->slot))
                        why = "slot " + rm->slot + "'s places are kept for " + std::to_string(kp) + " interactive job" + (kp == 1 ? "" : "s");
                    else {
                        int k = slot_share_of(cfg, rm->slot, *j);
                        if (k >= 0 && share_run[rm->slot][(size_t)k] >= cfg.slot_shares.at(rm->slot)[(size_t)k].share) {
                            auto uw = under_waiting.find(rm->slot);
                            if (uw != under_waiting.end() && !uw->second.empty())
                                why = "its share of slot " + rm->slot + " is in use while another share waits";
                        }
                    }
                    if (why.empty() && j->offload_mem_gb > kMachineClaimMaxGb && j->offload_mem_gb > avail_mem)
                        why = "its controller's claim here does not fit the memory available";
                    double need = j->gpu_mem_gb > 0 ? j->gpu_mem_gb : cfg.offload_min_gpu_free_gb;
                    auto fr = machine_gpu_left.find(name);
                    if (why.empty() && (need > 0 || (!j->gpu.empty() && j->gpu != "none")) && rm->gpus.empty())
                        why = "no GPU configured on this machine";
                    if (why.empty() && need > 0 && fr != machine_gpu_left.end() && fr->second < need) {
                        char gb[160];
                        std::snprintf(gb, sizeof gb, "%.0f GB of its card memory free, %.0f needed", std::max(0.0, fr->second), need);
                        why = gb;
                    }
                }
                if (why.empty()) { chosen = name; chosen_slot = rm->slot; break; }
                note += (note.empty() ? "" : "; ") + name + ": " + why;
            }
            /* step 2 ("Speed, always."): the machine has room; if this box can start it now too and its kind's runs here
             * are shorter by more than place_margin, here wins. Without both estimates the machine goes first. */
            bool here_faster = false;
            if (!chosen.empty()) {
                auto eh = j->run_est_s.find(""), er = j->run_est_s.find(chosen);
                bool both = eh != j->run_est_s.end() && er != j->run_est_s.end() && eh->second > 0 && er->second > 0;
                char why[240];
                if (both && eh->second < er->second * (1 - cfg.place_margin) && local_now(j)) {
                    std::snprintf(why, sizeof why, "here: about %.0f s against %.0f s on %s", eh->second, er->second, chosen.c_str());
                    d.placement = why;
                    here_faster = true;
                } else if (both) {
                    std::snprintf(why, sizeof why, "%s: about %.0f s there against %.0f s here", chosen.c_str(), er->second, eh->second);
                    d.placement = why;
                } else {
                    d.placement = chosen + ": the first machine with room (no run times of this kind to compare)";
                }
            }
            if (!chosen.empty() && !here_faster) {
                avail_mem -= j->offload_mem_gb;
                free_mem -= j->offload_mem_gb;
                auto fr = machine_gpu_left.find(chosen);    /* the next job of this pass sees what this one takes */
                if (fr != machine_gpu_left.end()) fr->second -= j->gpu_mem_gb > 0 ? j->gpu_mem_gb : cfg.offload_min_gpu_free_gb;
                take_slots(j);
                slots[chosen_slot]++;
                int k = slot_share_of(cfg, chosen_slot, *j);
                if (k >= 0 && ++share_run[chosen_slot][(size_t)k] >= cfg.slot_shares.at(chosen_slot)[(size_t)k].share)
                    under_waiting[chosen_slot].erase(k);
                d.launch = true;
                d.machine = chosen;
                out.push_back(d);
                continue;
            }
            if (!here_faster)
                offload_notes[j->id] = cfg.offload_machines.empty() ? std::string("no offload machine is configured") : note;
        }
        if (!j->machine.empty()) {
            /* a job on another machine: its slot was its limit. This box's memory and threads are not -- it neither
             * waits for them nor reserves them, so a big local job that waits for memory cannot starve it (2026-10-12:
             * a 0.25 GB worker controller at priority 100 waited behind the memory reserved for 21^3 jobs). Its controller's
             * claim is taken from what is left, so a local job behind it in this pass sees it. */
            avail_mem -= j->mem_gb;
            free_mem -= j->mem_gb;
            take_slots(j);
            d.launch = true;
            out.push_back(d);
            continue;
        }
        std::string gpu;
        if (j->gpu != "none") {
            std::string why, held;                     /* held: who is on each busy card it could use (2026-10-16) */
            for (const Gpu &g : cfg.gpus) {
                if (j->gpu != "any" && j->gpu != g.name) continue;
                auto r = reserved.find(g.name);
                if (r != reserved.end() && r->second != j->id) {
                    if (why.empty()) why = " (kept for job " + std::to_string(r->second) + ", which locks it)";
                    continue;
                }
                if (gpus[g.name]) {
                    auto lk = usage.gpus_locked.find(g.name);
                    if (why.empty() && lk != usage.gpus_locked.end()) why = " (locked by job " + std::to_string(lk->second) + ")";
                    auto h = holder.find(g.name);
                    if (h != holder.end())
                        held += (held.empty() ? "" : "; ") + (j->gpu == "any" ? g.name + ": job " : std::string("in use by job ")) +
                                std::to_string(h->second);
                    continue;
                }
                gpu = g.name;
                break;
            }
            if (gpu.empty()) {
                bool soon = false;
                if (j->gpu_fallback) {
                    /* the wait budget runs from when the job became runnable (Job::ready_since); a job never seen
                     * runnable by the service (a direct caller, an older path) keeps its submission */
                    const double since = j->ready_since > 0 ? j->ready_since
                                         : j->submitted.empty() ? 0 : iso_epoch(j->submitted);
                    const double age = since <= 0 ? 0 : std::max(0.0, (double)time(nullptr) - since);
                    for (const Gpu &g : cfg.gpus) {
                        if (j->gpu != "any" && j->gpu != g.name) continue;
                        auto eta = usage.gpu_available_in_s.find(g.name);
                        /* A card reserved or taken earlier in this pass has another job ahead.
                         * Its duration is unknown; do not promise the running holder's ETA. */
                        auto original = usage.gpu_jobs.find(g.name);
                        auto current = holder.find(g.name);
                        bool same_holder = original != usage.gpu_jobs.end() && !original->second.empty() &&
                            current != holder.end() && current->second == original->second.front();
                        if (!reserved.count(g.name) && !gpu_waiters.count(g.name) && same_holder && eta != usage.gpu_available_in_s.end() &&
                            eta->second >= 0 && eta->second <= std::max(0.0, j->gpu_wait_s-age) && age < j->gpu_wait_s)
                            soon = true;
                    }
                }
                if (j->gpu_fallback && !soon) {
                    d.reason = "CPU preparation: no GPU available or expected within the wait budget";
                } else {
                    d.reason = "waiting for gpu " + j->gpu + (why.empty() && !held.empty() ? " (" + held + ")" : why);
                    if (j->gpu_fallback) d.reason += " (expected soon; CPU fallback after wait budget)";
                    for (const Gpu &g : cfg.gpus) if (j->gpu == "any" || j->gpu == g.name) gpu_waiters.insert(g.name);
                    if (locks && j->gpu != "any" && !reserved.count(j->gpu)) {
                        d.reserves = j->gpu;
                        reserved[j->gpu] = j->id;
                    }
                    out.push_back(d);
                    continue;
                }
            }
        }
        int threads = std::min(j->cpu_request > 0 ? std::min(j->threads, j->cpu_request) : j->threads, cpu_cap);
        if (machine_mem > 0 && j->mem_gb > machine_mem) {
            std::snprintf(buf, sizeof buf, "claims %.1f GB, more than the machine's %.1f GB above the reserve", j->mem_gb, machine_mem);
            d.reason = buf;
            out.push_back(d);
            continue;
        }
        if (threads > avail_threads || j->mem_gb > avail_mem) {
            if (cfg.backfill_max_gb > 0 && j->gpu == "none" && j->mem_gb <= cfg.backfill_max_gb && threads <= cfg.backfill_max_threads &&
                j->mem_gb <= free_mem && threads <= free_threads && j->mem_gb <= pool_mem && threads <= pool_threads) {
                /* bounded backfill: small, really free, within the pool -- it starts in what the jobs ahead reserve */
                free_mem -= j->mem_gb;
                free_threads -= threads;
                pool_mem -= j->mem_gb;
                pool_threads -= threads;
                take_slots(j);
                d.launch = true;
                d.backfill = true;
                out.push_back(d);
                continue;
            }
            if (j->mem_gb > avail_mem) {
                if (mem_holders > 0 && j->mem_gb <= free_mem)
                    std::snprintf(buf, sizeof buf, "waiting for memory: needs %.1f GB; %.1f GB is free but kept for %d job%s ahead (job %lld%s: %.1f GB)",
                                  j->mem_gb, free_mem, mem_holders, mem_holders == 1 ? "" : "s", (long long)mem_holder, mem_holder_note.c_str(),
                                  mem_holder_gb);
                else
                    std::snprintf(buf, sizeof buf, "waiting for memory: needs %.1f GB, %.1f GB available%s", j->mem_gb, std::max(0.0, avail_mem),
                                  valve ? " (low-memory valve: claims count)" : "");
            }
            else if (cpu_holders > 0 && threads <= free_threads)
                std::snprintf(buf, sizeof buf, "waiting for CPU: needs %d threads; %d are free but kept for %d job%s ahead (job %lld%s: %d threads)",
                              threads, free_threads, cpu_holders, cpu_holders == 1 ? "" : "s", (long long)cpu_holder, cpu_holder_note.c_str(),
                              cpu_holder_threads);
            else std::snprintf(buf, sizeof buf, "waiting for CPU: needs %d threads, %d available", threads, std::max(0, avail_threads));
            d.reason = buf;
            if (j->mem_gb > avail_mem) d.reason += guard_note;
            if (locks && !gpu.empty() && !reserved.count(gpu)) {
                d.reserves = gpu;                    /* the card it found stays free for it */
                reserved[gpu] = j->id;
                d.reason += "; " + gpu + " is kept for it";
            }
            std::string note = d.first_for.empty() ? std::string() : ", next on the idle " + d.first_for;
            if (!note.empty()) d.reason += "; next on the idle " + d.first_for + " (it goes first for the threads and memory that free)";
            d.held_gb = std::min(j->mem_gb, std::max(0.0, avail_mem));
            if (d.held_gb > 0) { if (!mem_holders++) { mem_holder = j->id; mem_holder_gb = j->mem_gb; mem_holder_note = note; } }
            if (std::min(threads, avail_threads) > 0) {
                if (!cpu_holders++) { cpu_holder = j->id; cpu_holder_threads = threads; cpu_holder_note = note; }
            }
            avail_mem -= j->mem_gb;          /* reserved: nothing behind it may take its share */
            avail_threads -= threads;
            out.push_back(d);
            continue;
        }
        avail_mem -= j->mem_gb;
        avail_threads -= threads;
        free_mem -= j->mem_gb;
        free_threads -= threads;
        take_slots(j);
        if (!gpu.empty()) { gpus[gpu] = true; holder[gpu] = j->id; }
        d.launch = true;
        d.gpu = gpu;
        out.push_back(d);
    }
    for (Decision &d : out) {                     /* an offloaded job waiting here: why no machine took it */
        auto n = offload_notes.find(d.id);
        if (!d.launch && n != offload_notes.end() && !n->second.empty()) d.reason += "; not offloaded (" + n->second + ")";
        if (d.launch && d.machine.empty() && d.placement.empty() && n != offload_notes.end())
            d.placement = "here: no machine took it (" + n->second + ")";
    }
    return out;
}

/* ---- the orchestrator ------------------------------------------------------------ */

struct Orchestrator::Launch {
    int64_t id = 0;
    ProcSpec spec;
    ProcHandle h;
    std::string err, banner;
    std::string attempt_path, attempt_json;   /* a placed portable attempt: the runner's file, written off the lock */
    uint64_t log_offset = 0;
    int rc = -1;
};

struct Orchestrator::Snapshot {
    double built = 0;                       /* now_seconds() */
    Json status;
    std::vector<Json> list;                 /* the list entries, newest first */
    std::map<int64_t, Json> full;           /* each job's record with its summary */
};

struct Orchestrator::Recovery {
    std::vector<std::string> notes;
    std::map<std::string, std::vector<int64_t>> ids;
    void note(const std::string &line) { notes.push_back(line); std::fprintf(stderr, "[orchestrator] %s\n", line.c_str()); }
    void add(const std::string &kind, int64_t id) { ids[kind].push_back(id); }
    size_t count(const std::string &kind) const { auto it = ids.find(kind); return it == ids.end() ? 0 : it->second.size(); }
};

static std::string human_duration(double s);

/* a record from a file, if it parses and names the id its file does */
static bool load_record(const std::string &path, int64_t id, Job &j)
{
    std::string text;
    Json js;
    return store_read(path, text) && !json_parse(text, js) && !job_from_json(js, j) && j.id == id;
}

/* an unreadable file moved into jobs\corrupt as <name>.<stamp> (kept as evidence, never deleted); its new path, or "" */
static std::string quarantine(const std::string &state_dir, const std::string &path, const std::string &name)
{
    std::string dir = state_dir + ORCH_SEP "jobs" ORCH_SEP "corrupt";
    make_dirs(dir);
    std::string dest = dir + ORCH_SEP + name + "." + file_stamp();
    std::string why;
    return sys_rename(path, dest, false, false, why) ? dest : std::string();
}

int Orchestrator::init(const Config &cfg, std::string &err)
{
    Lock lk(mu_);
    cfg_ = cfg;
    started_ = now_seconds();
    boot_epoch_ = sys_boot_epoch();
    const std::string &sd = cfg_.state_dir;
    if (!make_dirs(sd + ORCH_SEP "jobs") || !make_dirs(sd + ORCH_SEP "logs") || !make_dirs(sd + ORCH_SEP "exits")) {
        err = "cannot create the state directories under " + sd;
        return -1;
    }
    store_.start(sd);
    Recovery rec;
    if (cfg_.cpu_admission == "measured") {
        /* the CPU envelope, before the running jobs are re-opened (reconcile asks each whether it is inside) */
        envelope_name_ = "Local\\vesuvius_orch_" + dir_tag(sd) + "_envelope";
        std::string env_err;
        envelope_open_ = proc_envelope_open(envelope_name_, env_err) == 0;
        if (!envelope_open_) {
            envelope_error_ = env_err;
            rec.note("CPU envelope " + envelope_name_ + " not open (" + env_err + "): every job counts its claim");
        } else {
            update_envelope(Usage(), sys_cores());          /* the whole cap until the first pass sees the jobs outside */
        }
    }
    std::fprintf(stderr, "[orchestrator] admission: cpu %s (jobs outside the envelope: %s), memory %s%s%s\n", cfg_.cpu_admission.c_str(),
                 cfg_.cpu_outside.c_str(), cfg_.mem_admission.c_str(),
                 envelope_open_ ? ("; CPU envelope " + envelope_name_ + " open").c_str() : "",
                 envelope_error_.empty() ? "" : ("; CPU envelope not open: " + envelope_error_).c_str());
    double now_epoch = (double)time(nullptr);

    /* the state file: the next id, the event seq, the pause, the boot it was written under */
    std::string text;
    Json st;
    std::string state_path = sd + ORCH_SEP "orchestrator_state.json";
    bool have_state = store_read(state_path, text) && !json_parse(text, st) && st.type == Json::Object;
    if (!have_state && file_exists(state_path))
        rec.note("orchestrator_state.json is unreadable (set aside as " + quarantine(sd, state_path, "orchestrator_state.json") +
                 "); ids and seq come from the files");
    if (have_state) {
        next_id_ = std::max<int64_t>(1, st.i64("next_id", 1));
        event_seq_ = std::max<int64_t>(0, st.i64("event_seq", 0));
        paused_ = st.flag("paused");
        paused_reason_ = st.str("paused_reason");
        paused_since_ = st.str("paused_since");
        hold_until_ = st.num("hold_until", 0);
        if (const Json *off = st.get("offload_off"))
            if (off->type == Json::Object) for (const auto &kv : off->o) if (kv.second.type == Json::String) offload_off_[kv.first] = kv.second.s;
        if (const Json *down = st.get("machine_down"))
            if (down->type == Json::Object)
                for (const auto &kv : down->o) if (kv.second.num("until") > now_epoch) machine_down_[kv.first] = {kv.second.num("until"), kv.second.str("why")};
        double prev_boot = st.num("boot_epoch", 0);
        previous_boot_differs_ = prev_boot > 0 && std::fabs(prev_boot - boot_epoch_) > 120;
    }

    /* the journal: the highest seq and job id, the newest events, every job's newest whole record */
    JournalScan js;
    if (journal_scan(sd + ORCH_SEP "events.jsonl", 10000, js)) rec.note("events.jsonl cannot be read; nothing is rebuilt from it");
    if (js.bad_lines)
        rec.note(std::to_string(js.bad_lines) + " torn or unreadable line(s) in events.jsonl skipped (a crash mid-append)");
    event_seq_ = std::max(event_seq_, js.max_seq);
    next_id_ = std::max(next_id_, js.max_job + 1);
    events_.assign(js.recent.begin(), js.recent.end());
    board_.assign(js.board.begin(), js.board.end());

    /* ids in use: every record file (readable or not), every log and exit file -- an unreadable record's id is never
     * handed out again (2026-10-08: the record of job 273 came back zero-filled, init skipped it and the next submit
     * took id 273 again) */
    for (const std::string &n : list_names(sd + ORCH_SEP "logs", "*.log")) next_id_ = std::max(next_id_, leading_id(n) + 1);
    for (const std::string &n : list_names(sd + ORCH_SEP "exits", "*.json")) next_id_ = std::max(next_id_, leading_id(n) + 1);
    std::set<int64_t> ids;
    for (const std::string &n : list_names(sd + ORCH_SEP "jobs", "*")) {
        bool tmp = false;
        int64_t id = record_id(n, tmp);
        if (id > 0) ids.insert(id);
    }
    /* a job the journal holds whole but whose record never reached the disk: the writer was behind when the serve
     * stopped (2026-10-08: a swap rehearsal on a busy D: lost its three newest jobs, though events.jsonl held them).
     * Writes land in order, so a journal-only job ABOVE the newest record file was simply not written yet: rebuild
     * it. One below it lost its file on purpose (the 10-08 queue reset archived records) and stays gone. */
    int64_t newest_file = ids.empty() ? 0 : *ids.rbegin();
    for (const auto &kv : js.records)
        if (kv.first > newest_file) ids.insert(kv.first);
    size_t records = 0;
    std::vector<int64_t> dirty;
    for (int64_t id : ids) {
        next_id_ = std::max(next_id_, id + 1);
        std::string path = sd + ORCH_SEP "jobs" ORCH_SEP + std::to_string(id) + ".json";
        bool exists = file_exists(path);
        Job j;
        if (exists && load_record(path, id, j)) { jobs_[id] = j; records++; continue; }
        /* unreadable or missing: the newest of its flushed temp file and the journal's copy */
        Job t, r;
        bool from_tmp = load_record(path + ".tmp", id, t);
        auto jr = js.records.find(id);
        bool from_journal = jr != js.records.end() && !job_from_json(jr->second, r) && r.id == id;
        std::string kept;
        if (exists) kept = quarantine(sd, path, std::to_string(id) + ".json");
        std::string where = exists ? "its record was unreadable (" + (kept.empty() ? std::string("left in place") : "set aside as " + kept) + ")"
                                   : "its record was missing";
        if (from_tmp && (!from_journal || t.rev >= r.rev)) {
            jobs_[id] = t;
            rec.note("job " + std::to_string(id) + ": " + where + "; recovered from its flushed temp file (rev " + std::to_string(t.rev) + ")");
        } else if (from_journal) {
            jobs_[id] = r;
            rec.note("job " + std::to_string(id) + ": " + where + "; rebuilt from the journal (rev " + std::to_string(r.rev) + ")");
        } else if (exists) {
            /* no copy anywhere (a journal from before 2026-10-08 holds no records): a stub keeps the id, its name and
             * its last known state, without a command */
            Job s;
            s.id = id;
            auto le = js.last_event.find(id);
            const Json *ev = le == js.last_event.end() ? nullptr : &le->second;
            s.name = ev ? ev->str("name", "job " + std::to_string(id)) : "job " + std::to_string(id);
            s.owner = ev ? ev->str("owner", "unknown") : "unknown";
            std::string last = ev ? ev->str("state") : "";
            if (state_ended(last)) {
                s.state = last;
                s.reason = ev->str("reason") + " [record rebuilt from events.jsonl without its command]";
            } else {
                s.state = "lost";
                s.reason = where + " and no copy of its command survives; it was " + (last.empty() ? std::string("in an unknown state") : last) +
                           " -- submit it again";
            }
            s.ended = now_iso();
            jobs_[id] = s;
            rec.note("job " + std::to_string(id) + ": " + where + "; no copy in the journal: kept as a stub (" + s.state + ", command unknown)");
        } else {
            continue;                              /* only a stray temp file that names no job anyone can recover */
        }
        rec.add("rebuilt", id);
        dirty.push_back(id);
    }
    /* a record write that a crash lost: the journal's copy is newer than the record on disk */
    for (const auto &kv : js.records) {
        auto it = jobs_.find(kv.first);
        if (it == jobs_.end() || std::find(dirty.begin(), dirty.end(), kv.first) != dirty.end()) continue;
        Job r;
        if (job_from_json(kv.second, r) || r.id != kv.first || r.rev <= it->second.rev) continue;
        rec.note("job " + std::to_string(r.id) + ": its record (rev " + std::to_string(it->second.rev) + ") lagged the journal (rev " +
                 std::to_string(r.rev) + "); the journal's copy is used");
        it->second = r;
        rec.add("rebuilt", r.id);
        dirty.push_back(r.id);
    }
    for (int64_t id : dirty) persist(jobs_[id]);
    for (auto &kv : jobs_) {
        kv.second.saved_reason_kind = reason_kind(kv.second.reason);
        if (!kv.second.submit_key.empty()) submit_keys_[kv.second.submit_key] = kv.first;
    }

    /* where each job stands now */
    for (auto &kv : jobs_) reconcile(kv.second, rec);

    bool rebooted = previous_boot_differs_ || rec.count("interrupted") || rec.count("requeued_on_reboot");
    if (rebooted && cfg_.recovery_hold_s > 0 && !paused_) hold_until_ = std::max(hold_until_, now_epoch + cfg_.recovery_hold_s);
    if (hold_until_ > 0 && hold_until_ <= now_epoch) hold_until_ = 0;
    if (cfg_.start_paused) { paused_ = true; paused_reason_ = "started paused (serve --paused)"; paused_since_ = now_iso(); }

    /* the report: what was found and done, kept in the status */
    recovery_ = Json::object();
    recovery_.set("at", Json::string(now_iso()));
    recovery_.set("boot", Json::string(iso_from_epoch(boot_epoch_)));
    recovery_.set("rebooted", Json::boolean(rebooted));
    recovery_.set("records", Json::number((double)records));
    for (const auto &kv : rec.ids) {
        Json a = Json::array();
        for (int64_t id : kv.second) a.push(Json::number((double)id));
        recovery_.set(kv.first, a);
    }
    recovery_.set("notes", str_array(rec.notes));
    recovery_.set("next_id", Json::number((double)next_id_));
    recovery_.set("event_seq", Json::number((double)event_seq_));
    if (hold_until_ > 0) recovery_.set("hold_until", Json::string(iso_from_epoch(hold_until_)));
    std::string summary = std::to_string(records) + " records";
    for (const auto &kv : rec.ids) summary += ", " + std::to_string(kv.second.size()) + " " + kv.first;
    summary += "; next id " + std::to_string(next_id_) + ", event seq " + std::to_string(event_seq_);
    if (rebooted) summary += "; the machine restarted (booted " + iso_from_epoch(boot_epoch_) + ")";
    if (paused_) summary += "; admissions paused: " + paused_reason_;
    else if (hold_until_ > 0)
        summary += "; admissions held until " + iso_from_epoch(hold_until_) + " (recovery hold: resume starts them now, pause keeps holding)";
    std::fprintf(stderr, "[orchestrator] recovery: %s\n", summary.c_str());
    service_event("service_start", summary);
    retire_records();
    refresh_memory(true);
    save_state();
    publish_snapshot(true);
    return 0;
}

bool Orchestrator::restarted_since(const std::string &iso) const
{
    double t = iso_epoch(iso);
    return t > 0 ? t < boot_epoch_ - 10 : previous_boot_differs_;
}

std::string Orchestrator::job_object_name(const Job &j) const
{
#ifdef _WIN32
    std::string n = "Local\\vesuvius_orch_" + dir_tag(cfg_.state_dir) + "_" + std::to_string(j.id);
    return j.attempt > 1 ? n + "_a" + std::to_string(j.attempt) : n;
#else
    /* POSIX: the path of the job's job file, beside its exit file (orch_proc.h) */
    return cfg_.state_dir + "/exits/" + std::to_string(j.id) + (j.attempt > 1 ? "_a" + std::to_string(j.attempt) : std::string()) + ".job";
#endif
}

std::string Orchestrator::exit_path_for(const Job &j) const
{
    return cfg_.state_dir + ORCH_SEP "exits" ORCH_SEP + std::to_string(j.id) + (j.attempt > 1 ? "_a" + std::to_string(j.attempt) : std::string()) + ".json";
}

static uint64_t tail_offset(const std::string &path, uint64_t window);

void Orchestrator::reconcile(Job &j, Recovery &rec)
{
    std::string id = std::to_string(j.id);
    if (state_active(j.state) && j.external_pid) {
        if (!j.gpu_fallback && j.gpu != "none" && j.gpu != "any" && j.gpu_assigned.empty()) j.gpu_assigned = j.gpu;
        uint64_t created = 0;
        if (proc_external_open(j.external_pid, j.external_created, j.external_handle, created) == 0) {
            rec.note("still tracking external pid " + std::to_string(j.external_pid) + " (job " + id + ")");
            rec.add("reattached", j.id);
            return;
        }
        j.state = "lost";
        j.reason = restarted_since(j.started) ? "the machine restarted while it ran; an adopted process does not survive that"
                                              : "the external process ended while the orchestrator was down";
        if (j.ended.empty()) j.ended = now_iso();
        persist(j);
        event(j, j.state);
        rec.add("lost", j.id);
        return;
    }
    if (state_active(j.state)) {
        bool was_stopping = j.state == "stopping";
        if (j.state == "starting") j.state = "running";      /* never written by this engine, but a record may say so */
        uint32_t shim = 0, code = 0;
        uint64_t created = 0;
        if (!j.job_name.empty() && proc_adopt(j.job_name, (uint64_t)j.id, j.h) == 0) {
            j.adopted = true;
            j.envelope = envelope_open_ ? proc_in_envelope(j.h) : 0;
            /* running since before the restart: past its warm-up already when it started that long ago */
            j.warm = !j.started.empty() && (double)time(nullptr) - iso_epoch(j.started) >= std::max(cfg_.cpu_warmup_s, cfg_.mem_warmup_s);
            j.started_at = now_seconds();
            if (j.mem_hold_gb < 0 && j.mem_peak_gb > 0) {
                /* a record without a hold (an engine before the hold): its lifetime peak, as of when it started or one
                 * mem_decay_s ago, whichever is later -- the time of that peak was not kept */
                double age = j.started.empty() ? 0.0 : std::max(0.0, (double)time(nullptr) - iso_epoch(j.started));
                j.mem_hold_gb = std::max(j.mem_peak_gb, j.mem_now_gb);
                j.mem_hold_base_gb = j.mem_now_gb;
                j.mem_hold_t = j.started_at - std::min(age, cfg_.mem_decay_s);
            }
            rec.note("re-opened running job " + id + " (" + j.name + ")");
            rec.add("reattached", j.id);
            return;
        }
        bool exited = !j.exit_path.empty() && proc_read_exit(j.exit_path, code) == 0;
        if (!exited && !j.exit_path.empty() &&
            ((j.shim_pid && proc_external_open(j.shim_pid, j.shim_created, j.shim_handle, created) == 0) ||
             (proc_find_shim(j.exit_path, shim) == 0 && proc_external_open(shim, 0, j.shim_handle, created) == 0 &&
              ((j.shim_pid = shim), (j.shim_created = created), true)))) {
            /* the job object is gone (a shim from before 2026-10-07 held no handle to it) but the job still runs:
             * supervise it through its shim */
            j.shim_tracked = true;
            j.started_at = now_seconds();
            rec.note("following running job " + id + " through its shim pid " + std::to_string(j.shim_pid) + " (" + j.name + ")");
            rec.add("followed", j.id);
            return;
        }
        if (exited) {
            j.exit_code = code;
            j.state = j.cancel_requested ? "cancelled" : code == 0 ? "succeeded" : "failed";
            j.reason = "ended while the orchestrator was down (exit " + std::to_string(code) + ")";
            if (j.ended.empty()) j.ended = now_iso();
            j.reboot_interruptions = 0;
            persist(j);
            event(j, j.state);
            rec.add("settled", j.id);
            return;
        }
        if (!restarted_since(j.started)) {
            j.state = "lost";
            j.reason = "ended while the orchestrator was down; no exit code";
            if (j.ended.empty()) j.ended = now_iso();
            persist(j);
            event(j, j.state);
            rec.add("lost", j.id);
            return;
        }
        /* the machine went down while it ran (2026-10-08: a power outage; every running job read as lost and every
         * job after it as blocked, for good) */
        double t0 = iso_epoch(j.started);
        j.reboot_interruptions++;
        j.ended = iso_from_epoch(boot_epoch_);
        if (j.cancel_requested) {
            j.state = "cancelled";
            j.reason = "cancelled; the machine restarted before it ended";
            persist(j);
            event(j, j.state);
            rec.add("cancelled", j.id);
            return;
        }
        j.state = "interrupted";
        j.reason = "the machine restarted while it ran (started " + j.started + (t0 > 0 ? ", at most " + human_duration(boot_epoch_ - t0) + " in" : "") +
                   "; up again " + iso_from_epoch(boot_epoch_) + ")";
        std::string policy = j.on_reboot.empty() ? cfg_.on_reboot : j.on_reboot;
        if (policy == "requeue" && !was_stopping && j.reboot_interruptions <= cfg_.max_reboot_requeues) {
            persist(j);
            event(j, j.state);
            requeue_job(j, "requeued automatically (on_reboot requeue): " + j.reason, false);
            rec.note("job " + id + " was running when the machine went down; requeued as attempt " + std::to_string(j.attempt) + " (" + j.name + ")");
            rec.add("requeued_on_reboot", j.id);
            return;
        }
        if (policy == "requeue" && !was_stopping)
            j.reason += "; not requeued automatically: " + std::to_string(j.reboot_interruptions) + " reboots in a row ended its runs (it may be causing them)";
        else if (was_stopping)
            j.reason += "; it was stopping";
        j.reason += " -- requeue it (orchestrator requeue " + id + ") or cancel it";
        persist(j);
        event(j, j.state);
        rec.note("job " + id + " was running when the machine went down: interrupted (" + j.name + ")");
        rec.add("interrupted", j.id);
        return;
    }
    if (j.state == "queued" && !j.external_pid) {
        if (j.argv.empty()) {
            j.state = "lost";
            j.reason = "queued, but its record holds no command -- submit it again";
            j.ended = now_iso();
            persist(j);
            event(j, j.state);
            rec.add("lost", j.id);
            return;
        }
        /* a launch whose record never reached the disk: its attempt's job object or exit file says it ran */
        std::string name = job_object_name(j), exitp = exit_path_for(j);
        uint32_t code = 0;
        ProcHandle h;
        if (proc_adopt(name, (uint64_t)j.id, h) == 0) {
            j.h = h;
            j.envelope = envelope_open_ ? proc_in_envelope(j.h) : 0;
            j.warm = false;                                 /* when it started is not known: a warm-up from now */
            j.job_name = name;
            j.exit_path = exitp;
            j.state = "running";
            j.adopted = true;
            j.started = now_iso();
            j.started_at = now_seconds();
            j.reason = "running, though its record said queued (its job object was re-opened)";
            if (j.log_path.empty()) j.log_path = cfg_.state_dir + ORCH_SEP "logs" ORCH_SEP + id + ".log";
            j.log_offset = tail_offset(j.log_path, 64u << 10);
            persist(j);
            event(j, "started");
            rec.note("job " + id + " was running though its record said queued: re-opened");
            rec.add("reattached", j.id);
            return;
        }
        if (proc_read_exit(exitp, code) == 0) {
            j.exit_path = exitp;
            j.exit_code = code;
            j.state = code == 0 ? "succeeded" : "failed";
            j.reason = "it ran while its record said queued; settled from its exit file (exit " + std::to_string(code) + ")";
            j.ended = now_iso();
            persist(j);
            event(j, j.state);
            rec.add("settled", j.id);
        }
    }
}

void Orchestrator::persist(Job &j)
{
    j.rev++;
    j.saved_reason_kind = reason_kind(j.reason);
    store_.put_record(j.id, job_to_json(j).dump(true));
    snap_dirty_ = true;
}

void Orchestrator::set_reason(Job &j, const std::string &reason)
{
    if (j.reason == reason) return;
    j.reason = reason;
    /* "needs 200.0 GB, 15.1 GB available": the numbers move every tick; the record is written when what the job waits
     * for changes (2026-10-08: rewriting every waiting record every tick, through write-through renames, is what
     * starved the API) */
    if (reason_kind(reason) != j.saved_reason_kind) persist(j);
    else snap_dirty_ = true;
}

void Orchestrator::event(const Job &j, const std::string &what)
{
    Json e = Json::object();
    e.set("seq", Json::number(0));
    e.set("time", Json::string(now_iso()));
    e.set("job", Json::number((double)j.id));
    e.set("name", Json::string(j.name));
    e.set("owner", Json::string(j.owner));
    e.set("state", Json::string(j.state));
    e.set("event", Json::string(what));
    e.set("reason", Json::string(j.reason));
    if (j.attempt > 1) e.set("attempt", Json::number(j.attempt));
    {
        std::lock_guard<std::mutex> g(ev_mu_);
        e.set("seq", Json::number((double)++event_seq_));
        events_.push_back(e);
        if (events_.size() > 10000) events_.erase(events_.begin(), events_.begin() + 1000);
    }
    ev_cv_.notify_all();
    /* the journal line of a key transition carries the whole record: the write-ahead copy a restart rebuilds from */
    bool whole = j.id > 0 && (what == "submitted" || what == "adopted" || what == "started" || what == "requeued" || what == "memory_policy" ||
                              what == "claim_changed" || what == "resources_changed" || what == j.state);
    if (whole) {
        Json line = e;
        line.set("record", job_to_json(j));
        store_.put_journal(line.dump());
    } else {
        store_.put_journal(e.dump());
    }
    save_state();
    snap_dirty_ = true;
}

void Orchestrator::service_event(const std::string &what, const std::string &reason)
{
    Job svc;
    svc.id = 0;
    svc.name = "orchestrator";
    svc.owner = "orchestrator";
    svc.state = paused_ ? "paused" : "serving";
    svc.reason = reason;
    event(svc, what);
}

void Orchestrator::save_state()
{
    Json s = Json::object();
    s.set("next_id", Json::number((double)next_id_));
    {
        std::lock_guard<std::mutex> g(ev_mu_);
        s.set("event_seq", Json::number((double)event_seq_));
    }
    s.set("paused", Json::boolean(paused_));
    s.set("paused_reason", Json::string(paused_reason_));
    s.set("paused_since", Json::string(paused_since_));
    s.set("hold_until", Json::number(hold_until_));
    if (!offload_off_.empty() || !machine_down_.empty()) {     /* offloading (2026-11-03): a restart or a handover keeps it */
        Json off = Json::object(), down = Json::object();
        for (const auto &kv : offload_off_) off.set(kv.first, Json::string(kv.second));
        for (const auto &kv : machine_down_) {
            Json x = Json::object();
            x.set("until", Json::number(kv.second.first));
            x.set("why", Json::string(kv.second.second));
            down.set(kv.first, x);
        }
        s.set("offload_off", off);
        s.set("machine_down", down);
    }
    s.set("boot_epoch", Json::number(std::floor(boot_epoch_)));
    s.set("boot", Json::string(iso_from_epoch(boot_epoch_)));
    s.set("pid", Json::number((double)sys_pid()));
    s.set("written", Json::string(now_iso()));
    store_.put_state(s.dump(true));
}

Orchestrator::~Orchestrator()
{
    if (machine_prober_) {                    /* its thread holds its own reference: asked to stop, never waited for */
        {
            std::lock_guard<std::mutex> g(machine_prober_->mu);
            machine_prober_->stop = true;
        }
        machine_prober_->cv.notify_all();
    }
    if (gpu_sampler_) {                       /* its thread holds its own reference: asked to stop, never waited for */
        {
            std::lock_guard<std::mutex> g(gpu_sampler_->mu);
            gpu_sampler_->stop = true;
        }
        gpu_sampler_->cv.notify_all();
    }
    {
        std::lock_guard<std::mutex> g(tail_mu_);
        tail_stop_ = true;
    }
    tail_cv_.notify_all();
    for (auto &w : tail_workers_) if (w->th.joinable()) w->th.join();
    for (auto &kv : jobs_) {
        proc_close(kv.second.h);
        proc_external_close(kv.second.external_handle);
        proc_external_close(kv.second.shim_handle);
    }
    store_.stop();
}

void Orchestrator::kill_job(Job &j, uint32_t code)
{
    if (j.shim_tracked) proc_kill_tree(j.shim_pid, code);
    else proc_kill(j.h, code);
}

void Orchestrator::finish(Job &j, const std::string &state, const std::string &reason)
{
    j.state = state;
    j.reason = reason;
    j.ended = now_iso();
    memory_dirty_ = true;
    if (!j.stages.empty() && j.stages.back().ended.empty()) j.stages.back().ended = j.ended;
    proc_close(j.h);
    proc_external_close(j.external_handle);
    proc_external_close(j.shim_handle);
    j.shim_tracked = false;
    j.status_dirty = false;
    j.launch_gpu.clear();
    if (state == "succeeded" || state == "failed" || state == "cancelled") j.reboot_interruptions = 0;   /* a run that ended by itself */
    persist(j);
    event(j, state);
}

Orchestrator::Launch Orchestrator::prepare_launch(Job &j, const std::string &gpu, const std::string &machine)
{
    Launch l;
    l.id = j.id;
    if (!machine.empty()) {
        /* an offloaded attempt (2026-11-03): it runs on `machine`, holds that machine's slot and claims only its
         * controller's memory here; its claim here before is kept for the next attempt (requeue_job). Its peak here is
         * the controller's, so its memory history goes under its own key, never the workload's: a later run here must not
         * learn a controller's 1 GB as the job's need. */
        const RemoteMachine *rm = machines_find(cfg_.machines, machine);
        j.placed = machine;
        j.placed_slot = rm ? rm->slot : std::string();
        j.placed_local_gb = j.mem_gb;
        j.mem_gb = j.offload_mem_gb;
        j.memory_history_key = "offload:" + machine + ":" + memory_identity(j);
        if (j.portable) {
            /* step 1: the runner does the work there; its stop file is the job's own, else one of the attempt's, so a
             * cancel reaches the remote run (cancel_locked) */
            std::string tag = std::to_string(j.id) + "." + std::to_string(j.attempt);
            l.attempt_path = cfg_.state_dir + ORCH_SEP "attempts" ORCH_SEP + tag + ".json";
            j.placed_stop = !j.stop_file.empty() ? j.stop_file : cfg_.state_dir + ORCH_SEP "stops" ORCH_SEP + tag + ".stop";
            Json a = Json::object();
            a.set("schema", Json::string("orchestrator-attempt-v1"));
            a.set("job", Json::number((double)j.id));
            a.set("attempt", Json::number(j.attempt));
            a.set("name", Json::string(j.name));
            a.set("machine", Json::string(machine));
            if (rm && !rm->bin_dir.empty()) a.set("bin_dir", Json::string(rm->bin_dir));
            a.set("argv", str_array(j.argv));
            a.set("cwd", Json::string(j.cwd));
            Json env = Json::object();
            for (const auto &kv : j.env) env.set(kv.first, Json::string(kv.second));
            a.set("env", env);
            a.set("threads", Json::number(j.threads));
            a.set("gpu_mem_gb", Json::number(j.gpu_mem_gb > 0 ? j.gpu_mem_gb : cfg_.offload_min_gpu_free_gb));
            a.set("root", Json::string(cfg_.root));
            Json pl = Json::object();
            pl.set("inputs", str_array(j.place_inputs));
            pl.set("outputs", str_array(j.place_outputs));
            pl.set("exact", str_array(j.place_exact));
            pl.set("python", Json::string(j.place_python));
            pl.set("engines", str_array(j.place_engines));
            a.set("place", pl);
            l.attempt_json = a.dump(true);
        }
    }
    j.job_name = job_object_name(j);
    j.exit_path = exit_path_for(j);
    if (j.log_path.empty()) j.log_path = cfg_.state_dir + ORCH_SEP "logs" ORCH_SEP + std::to_string(j.id) + ".log";
    ProcSpec &spec = l.spec;
    spec.argv = j.argv;
    if (!l.attempt_path.empty()) {                    /* a placed portable attempt: the runner, on its attempt file */
        spec.argv = runner_argv();
        spec.argv.push_back(l.attempt_path);
    }
    spec.cwd = j.cwd;
    spec.env = j.env;
    spec.env.push_back({"OMP_NUM_THREADS", std::to_string(j.threads)});
    spec.env.push_back({"VESUVIUS_THREADS", std::to_string(j.threads)});
    spec.env.push_back({"ORCH_JOB_ID", std::to_string(j.id)});
    spec.env.push_back({"ORCH_ATTEMPT", std::to_string(j.attempt)});
    spec.env.push_back({"ORCH_URL", "http://127.0.0.1:" + std::to_string(cfg_.port)});
    /* 2026-10-12: the job's graceful stop file, and the machine a job on another machine was admitted for (by its
     * slot): remote_job.py takes --stop-file and --machine from them, and refuses to run on a different machine */
    if (!l.attempt_path.empty()) spec.env.push_back({"ORCH_STOP_FILE", j.placed_stop});
    else if (!j.stop_file.empty()) spec.env.push_back({"ORCH_STOP_FILE", j.stop_file});
    if (!job_run_machine(j).empty()) spec.env.push_back({"ORCH_MACHINE", job_run_machine(j)});
    /* GPU indices are nvidia-smi's (PCI bus order); CUDA's default order is fastest first */
    spec.env.push_back({"CUDA_DEVICE_ORDER", "PCI_BUS_ID"});
    for (const Gpu &g : cfg_.gpus) if (g.name == gpu) spec.env.push_back({"CUDA_VISIBLE_DEVICES", std::to_string(g.index)});
    if (gpu.empty()) spec.env.push_back({"CUDA_VISIBLE_DEVICES", ""});
    spec.log_path = j.log_path;
    spec.exit_path = j.exit_path;
    spec.job_name = j.job_name;
    spec.mem_cap = j.mem_cap ? (uint64_t)(j.mem_gb * (1 + cfg_.mem_cap_margin) * kGB) : 0;
    j.mem_limit_gb = (double)spec.mem_cap / kGB;
    spec.completion_key = (uint64_t)j.id;
    if (j.attempt > 1)
        l.banner = "==== orchestrator: attempt " + std::to_string(j.attempt) + " of job " + std::to_string(j.id) + " starts " + now_iso() +
                   (j.reason.empty() ? std::string() : " (" + j.reason + ")") + " ====";
    j.state = "starting";                 /* counted as running by admission until the launch completes */
    j.admitted_threads = j.cpu_request;   /* the CPU autopilot's request it was admitted with (0 = its claim) */
    j.launch_gpu = gpu;
    j.reason.clear();
    return l;
}

/* CreateProcess and the log file: off the scheduler lock, since both can wait on a busy disk */
void Orchestrator::run_launch(Launch &l)
{
    if (!l.attempt_path.empty()) {         /* the runner's attempt file, and no stale stop file of this attempt */
        size_t cut = l.attempt_path.find_last_of("\\/");
        if (cut != std::string::npos) make_dirs(l.attempt_path.substr(0, cut));
        std::string werr;
        if (!store_write_atomic(l.attempt_path, l.attempt_json, werr)) {
            l.rc = -1;
            l.err = "cannot write the attempt file " + l.attempt_path + ": " + werr;
            return;
        }
        for (const auto &kv : l.spec.env)
            if (kv.first == "ORCH_STOP_FILE") {
                size_t c2 = kv.second.find_last_of("\\/");
                if (c2 != std::string::npos) make_dirs(kv.second.substr(0, c2));
                sys_remove_file(kv.second);
            }
    }
    sys_remove_file(l.spec.exit_path);     /* this attempt's exit file can only be a stale one */
    if (!l.banner.empty()) append_line(l.spec.log_path, l.banner);
    l.log_offset = file_size(l.spec.log_path);
    l.rc = proc_launch(l.spec, l.h, l.err);
}

void Orchestrator::complete_launch(Launch &l)
{
    auto it = jobs_.find(l.id);
    if (it == jobs_.end()) { proc_close(l.h); return; }
    Job &j = it->second;
    if (l.rc) { finish(j, "failed", "launch: " + l.err); return; }
    j.h = l.h;
    j.state = "running";
    j.envelope = l.h.enveloped ? 1 : 0;
    j.warm = false;
    j.cpu_samples.clear();
    j.cpu_cores = j.cpu_p90 = -1;
    j.cpu_peak = -1;
    j.started = now_iso();
    j.started_at = now_seconds();
    j.gpu_assigned = j.launch_gpu;
    j.launch_gpu.clear();
    j.shim_pid = l.h.pid;
    j.shim_created = l.h.created;
    j.log_offset = l.log_offset;
    persist(j);
    event(j, "started");
    if (j.cancel_requested) { j.reason = "cancelled"; kill_job(j, 1); }   /* cancelled while it was starting */
}

/* text cut to `n` bytes at a UTF-8 boundary, control characters dropped */
static std::string clip_text(const std::string &s, size_t n)
{
    std::string out;
    for (unsigned char c : s) if (c >= 0x20 || c == '\t') out += (char)c;
    if (out.size() > n) {
        size_t cut = n;
        while (cut > 0 && ((unsigned char)out[cut] & 0xC0) == 0x80) cut--;
        out = out.substr(0, cut) + "...";
    }
    return out;
}

/* "0.42", "42%" or "3/7" -> 0.42, 0.42, 0.43; -1 when it is none of them */
static double parse_progress(const std::string &s)
{
    std::string t = trim(s);
    if (t.empty()) return -1;
    char *end = nullptr;
    double a = std::strtod(t.c_str(), &end);
    if (end == t.c_str()) return -1;
    std::string rest = trim(end);
    if (rest.empty()) return a >= 0 && a <= 1 ? a : -1;
    if (rest == "%") return a >= 0 && a <= 100 ? a / 100.0 : -1;
    if (rest[0] == '/') {
        double b = std::strtod(rest.c_str() + 1, nullptr);
        return b > 0 && a >= 0 ? std::min(1.0, a / b) : -1;
    }
    return -1;
}

/* the offset of the first whole line in the last `window` bytes of a file (an adopted job's log is followed from its
 * latest lines, so the status it last reported shows at once) */
static uint64_t tail_offset(const std::string &path, uint64_t window)
{
    uint64_t size = file_size(path);
    if (size <= window) return 0;
    FILE *f = sys_fopen(path, "rb");
    if (!f) return size;
    sys_fseek64(f, (int64_t)(size - window), SEEK_SET);
    std::string text((size_t)window, '\0');
    size_t got = fread(&text[0], 1, text.size(), f);
    fclose(f);
    size_t nl = text.find('\n');
    return nl == std::string::npos || nl >= got ? size : size - window + nl + 1;
}

static std::string human_duration(double s)
{
    char b[64];
    s = std::max(0.0, s);
    if (s < 90) std::snprintf(b, sizeof b, "%d s", (int)s);
    else if (s < 5400) std::snprintf(b, sizeof b, "%d min", (int)std::lround(s / 60));
    else if (s < 2 * 86400) std::snprintf(b, sizeof b, "%d h %02d min", (int)(s / 3600), (int)std::fmod(s / 60, 60));
    else std::snprintf(b, sizeof b, "%.1f days", s / 86400);
    return b;
}

static std::string human_gb(double g)
{
    char b[32];
    std::snprintf(b, sizeof b, g >= 100 ? "%.0f GB" : g >= 10 ? "%.1f GB" : "%.2f GB", g);
    return b;
}

/* one sentence on where a job stands, for people: the dashboard and the jobs list */
static std::string job_summary(const Job &j)
{
    double now = (double)time(nullptr);
    double t0 = iso_epoch(j.started), t1 = j.ended.empty() ? now : iso_epoch(j.ended);
    std::string ran = t0 > 0 ? human_duration(t1 - t0) : "";
    std::string why = j.reason.empty() ? "" : ": " + j.reason;
    std::string run = j.attempt > 1 ? " (attempt " + std::to_string(j.attempt) + ")" : "";
    const std::string &s = j.state;
    if (s == "queued") return "queued" + (j.submitted.empty() ? "" : " for " + human_duration(now - iso_epoch(j.submitted))) + run + why;
    if (s == "held") return j.reason.empty() ? "held until someone releases it" + run : "held" + run + why;
    if (s == "starting") return "starting" + run;
    if (s == "running" || s == "stopping") {
        std::string out = s + " for " + (ran.empty() ? "?" : ran) + run;
        if (j.backfilled) out += " (backfilled)";
        if (!j.machine.empty()) out += " on " + j.machine + " (its controller runs here)";
        else if (!j.placed.empty()) out += " on " + j.placed + " (offloaded; its controller runs here)";
        if (j.external_pid) out += " (adopted process " + std::to_string(j.external_pid) + ")";
        out += "; " + human_gb(j.mem_now_gb) + (j.mem_now_gb > j.mem_gb ? " in use, over its " : " in use of its ") + human_gb(j.mem_gb) + " claim";
        if (!j.claim_changes.empty())
            out += " (set by " + (j.claim_changes.back().by.empty() ? std::string("hand") : j.claim_changes.back().by) + ")";
        if (job_run_machine(j).empty() && j.cpu_cores >= 0) {
            char cores[64];
            std::snprintf(cores, sizeof cores, "; %.1f cores of its %d threads", j.cpu_cores, j.threads);
            out += cores;
        }
        if (!j.last_line_time.empty()) out += "; last output " + human_duration(now - iso_epoch(j.last_line_time)) + " ago";
        if (s == "stopping" && !j.reason.empty()) out += "; " + j.reason;
        return out;
    }
    if (s == "succeeded") return "succeeded" + (ran.empty() ? "" : " after " + ran) + run;
    if (s == "failed") return "failed" + (ran.empty() ? "" : " after " + ran) + run + why;
    if (s == "cancelled") return j.started.empty() ? "cancelled before it started" + run : "cancelled after " + ran + run + (j.reason == "cancelled" ? "" : why);
    return s + run + why;
}

void Orchestrator::apply_report(Job &j, const std::string *stage, const std::string *text, double progress)
{
    std::string now = now_iso();
    bool new_stage = false;
    if (stage && !trim(*stage).empty() && trim(*stage) != j.stage) {
        if (!j.stages.empty() && j.stages.back().ended.empty()) j.stages.back().ended = now;
        j.stage = clip_text(trim(*stage), 80);
        j.stages.push_back({j.stage, now, "", ""});
        if (j.stages.size() > 64) j.stages.erase(j.stages.begin());
        j.progress = -1;                                  /* a stage reports its own progress */
        if (!text) j.status_text.clear();
        new_stage = true;
    }
    if (text) {
        j.status_text = clip_text(trim(*text), 300);
        if (!j.stages.empty() && j.stages.back().ended.empty()) j.stages.back().text = j.status_text;
    }
    if (progress >= 0) j.progress = std::min(1.0, progress);
    j.status_time = now;
    if (new_stage || now_seconds() - j.status_saved_at >= cfg_.status_save_s) {
        persist(j);
        j.status_saved_at = now_seconds();
        j.status_dirty = false;
    } else {
        j.status_dirty = true;
        snap_dirty_ = true;
    }
    if (new_stage) event(j, "stage: " + j.stage);
}

/* "[orch] stage <name>[: text]", "[orch] status <text>" and "[orch] progress <p>" lines set the job's status; any
 * other line is its latest output */
void Orchestrator::scan_status(Job &j, const std::string &text)
{
    size_t pos = 0;
    while (pos < text.size()) {
        size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) nl = text.size();
        std::string line = text.substr(pos, nl - pos);
        pos = nl + 1;
        size_t cr = line.find_last_of('\r', line.size() > 1 ? line.size() - 2 : 0);
        if (cr != std::string::npos && cr + 1 < line.size()) line = line.substr(cr + 1);   /* progress bars redraw with \r */
        line = trim(line);
        if (line.empty()) continue;
        size_t at = line.find("[orch] ");                 /* anywhere: tools prefix their lines (time stamps) */
        if (at != std::string::npos) {
            std::string cmd = line.substr(at + 7), rest;
            size_t sp = cmd.find(' ');
            rest = sp == std::string::npos ? "" : trim(cmd.substr(sp + 1));
            cmd = cmd.substr(0, sp);
            if (cmd == "stage") {
                size_t colon = rest.find(':');
                std::string name = trim(rest.substr(0, colon));
                if (colon == std::string::npos) apply_report(j, &name, nullptr, -1);
                else { std::string t = trim(rest.substr(colon + 1)); apply_report(j, &name, &t, -1); }
                continue;
            }
            if (cmd == "status") { apply_report(j, nullptr, &rest, -1); continue; }
            if (cmd == "progress") { double p = parse_progress(rest); if (p >= 0) apply_report(j, nullptr, nullptr, p); continue; }
        }
        j.last_line = clip_text(line, 240);
        j.last_line_time = now_iso();
        j.status_dirty = true;
        snap_dirty_ = true;
    }
}

int64_t Orchestrator::report(int64_t id, uint32_t pid, const Json &body, std::string &err)
{
    Lock lk(mu_);
    return report_locked(id, pid, body, err);
}

int64_t Orchestrator::report_locked(int64_t id, uint32_t pid, const Json &body, std::string &err)
{
    if (body.type != Json::Object) { err = "a report is a JSON object {stage?, text?, progress?}"; return -1; }
    if (!id) {
        std::vector<uint32_t> roots;
        std::map<uint32_t, int64_t> by_root;
        for (const auto &kv : jobs_) {
            const Job &j = kv.second;
            if (j.state != "running" && j.state != "stopping") continue;
            if (j.external_pid) { roots.push_back(j.external_pid); by_root[j.external_pid] = j.id; }
            if (j.shim_pid) { roots.push_back(j.shim_pid); by_root[j.shim_pid] = j.id; }
        }
        ProcTable t;
        uint32_t root = pid && !roots.empty() && proc_table(t) == 0 ? proc_ancestor_in(t, pid, roots) : 0;
        if (!root) { err = "process " + std::to_string(pid) + " belongs to no running job"; return -1; }
        id = by_root[root];
    }
    auto it = jobs_.find(id);
    if (it == jobs_.end()) { err = "no such job"; return -1; }
    Job &j = it->second;
    if (state_ended(j.state)) { err = "the job already ended (" + j.state + ")"; return -1; }
    const Json *stage = body.get("stage"), *text = body.get("text"), *progress = body.get("progress");
    std::string s = stage && stage->type == Json::String ? stage->s : "", t = text && text->type == Json::String ? text->s : "";
    double p = -1;
    if (progress && progress->type == Json::Number) p = progress->n >= 0 && progress->n <= 1 ? progress->n : -1;
    else if (progress && progress->type == Json::String) p = parse_progress(progress->s);
    if (!stage && !text && p < 0) { err = "a report needs stage, text or progress"; return -1; }
    apply_report(j, stage ? &s : nullptr, text ? &t : nullptr, p);
    return id;
}

void tail_read(const TailRequest &q, TailResult &r)
{
    r.id = q.id;
    r.attempt = q.attempt;
    r.exit = q.exit;
    r.final = q.final;
    r.offset = q.offset;
    if (q.exit) {
        uint32_t code = 0;
        r.have = proc_read_exit(q.path, code, &r.cpu_s) == 0;
        r.code = code;
        return;
    }
    uint64_t size = file_size(q.path);
    if (size < q.offset) { r.reset = true; return; }       /* replaced or truncated (or gone: size 0) */
    if (size == q.offset) { r.eof = true; return; }
    FILE *f = sys_fopen(q.path, "rb");
    if (!f) { r.eof = true; return; }                       /* it cannot be opened: nothing more will be read from it */
    sys_fseek64(f, (int64_t)q.offset, SEEK_SET);
    size_t want = (size_t)std::min<uint64_t>(size - q.offset, 8u << 20);
    std::string text(want, '\0');
    size_t got = fread(&text[0], 1, want, f);
    fclose(f);
    text.resize(got);
    r.eof = got == size - q.offset;
    size_t last_nl = text.rfind('\n');
    if (last_nl == std::string::npos) {
        if (got == want && want == (8u << 20)) r.consumed = got;   /* an 8 MB line: skip it */
        return;
    }
    text.resize(last_nl + 1);
    r.consumed = text.size();
    r.text = std::move(text);
}

std::string volume_of(const std::string &path)
{
    if (path.size() >= 2 && path[1] == ':') return std::string(1, (char)std::toupper((unsigned char)path[0])) + ":";
    if (path.size() > 2 && (path[0] == '\\' || path[0] == '/') && (path[1] == '\\' || path[1] == '/')) {
        size_t a = path.find_first_of("\\/", 2);
        if (a == std::string::npos) return path;
        size_t b = path.find_first_of("\\/", a + 1);
        return b == std::string::npos ? path : path.substr(0, b);
    }
    return "";
}

void Orchestrator::test_tail_hook(std::function<void(const std::string &)> hook)
{
    std::lock_guard<std::mutex> g(tail_mu_);
    tail_hook_ = std::move(hook);
}

/* one volume's reader: each pass reads what the scheduler posted, without a lock; an answer the scheduler has not applied
 * yet is not read again */
void Orchestrator::tail_worker(TailWorker *w)
{
    std::unique_lock<std::mutex> lk(tail_mu_);
    uint64_t seen = 0;
    for (;;) {
        tail_cv_.wait(lk, [&] { return tail_stop_ || w->gen != seen; });
        if (tail_stop_) return;
        seen = w->gen;
        std::vector<TailRequest> reqs = w->wanted;
        std::function<void(const std::string &)> hook = tail_hook_;
        double t0 = now_seconds();
        w->busy_since = t0;
        lk.unlock();
        std::vector<TailResult> out;
        std::set<std::pair<int64_t, int>> live;
        for (const TailRequest &q : reqs) {
            std::pair<int64_t, int> key(q.id, q.attempt * 2 + (q.exit ? 1 : 0));
            live.insert(key);
            auto p = w->pending.find(key);
            if (p != w->pending.end() && p->second == q.offset) continue;
            if (hook) hook(q.path);
            TailResult r;
            tail_read(q, r);
            if (q.exit || q.final || r.consumed || r.reset) {
                w->pending[key] = q.offset;
                out.push_back(std::move(r));
            } else {
                w->pending.erase(key);
            }
        }
        for (auto it = w->pending.begin(); it != w->pending.end();) it = live.count(it->first) ? std::next(it) : w->pending.erase(it);
        double took = now_seconds() - t0;
        if (took > 5)
            std::fprintf(stderr, "[orchestrator] slow disk: reading %zu job log(s) / exit file(s) on %s took %.1f s\n", reqs.size(),
                         w->volume.empty() ? "(relative paths)" : w->volume.c_str(), took);
        lk.lock();
        for (TailResult &r : out) tail_results_.push_back(std::move(r));
        w->done = seen;
        w->busy_since = 0;
        tail_done_cv_.notify_all();
    }
}

/* the log tail's pass, under the scheduler lock: apply late answers, post every running job's log and every dead job's
 * exit file to its volume's reader, wait at most tail_wait_s, apply what came back */
void Orchestrator::tail_cycle()
{
    auto apply_results = [this] {
        std::vector<TailResult> rs;
        {
            std::lock_guard<std::mutex> g(tail_mu_);
            rs.swap(tail_results_);
        }
        for (const TailResult &r : rs) {
            auto it = jobs_.find(r.id);
            if (it != jobs_.end() && it->second.attempt == r.attempt) apply_tail(it->second, r);
        }
    };
    apply_results();
    std::map<std::string, std::vector<TailRequest>> want;
    for (auto &kv : jobs_) {
        Job &j = kv.second;
        if (j.state != "running" && j.state != "stopping") continue;
        bool dead = j.dead_at > 0;
        if (j.log_path.empty()) {
            j.log_drained = dead;
        } else if (!(dead && j.log_drained)) {
            TailRequest q;
            q.id = j.id;
            q.attempt = j.attempt;
            q.final = dead;
            q.path = j.log_path;
            q.offset = j.log_offset;
            want[volume_of(q.path)].push_back(q);
        }
        if (dead && !j.external_pid && !j.exit_read) {
            if (j.exit_path.empty()) {
                j.exit_read = true;
                j.exit_have = false;
            } else {
                TailRequest q;
                q.id = j.id;
                q.attempt = j.attempt;
                q.exit = true;
                q.path = j.exit_path;
                want[volume_of(q.path)].push_back(q);
            }
        }
    }
    std::vector<std::pair<TailWorker *, uint64_t>> posted;
    {
        std::lock_guard<std::mutex> g(tail_mu_);
        for (auto &w : tail_workers_) {
            auto it = want.find(w->volume);
            if (it == want.end()) {
                if (!w->wanted.empty()) { w->wanted.clear(); w->gen++; }
                continue;
            }
            w->wanted = std::move(it->second);
            w->gen++;
            posted.push_back({w.get(), w->gen});
            want.erase(it);
        }
        for (auto &kv : want) {                           /* a volume without a reader yet */
            tail_workers_.push_back(std::make_unique<TailWorker>());
            TailWorker *w = tail_workers_.back().get();
            w->volume = kv.first;
            w->wanted = std::move(kv.second);
            w->gen = 1;
            posted.push_back({w, w->gen});
            w->th = std::thread([this, w] { tail_worker(w); });
        }
    }
    tail_cv_.notify_all();
    if (!posted.empty() && cfg_.tail_wait_s > 0) {
        std::unique_lock<std::mutex> g(tail_mu_);
        tail_done_cv_.wait_for(g, std::chrono::duration<double>(cfg_.tail_wait_s), [&] {
            for (const auto &p : posted) if (p.first->done < p.second) return false;
            return true;
        });
    }
    apply_results();
}

/* one answer: an exit file's code, or a log's lines -- the old watch_log's status scan and watches */
void Orchestrator::apply_tail(Job &j, const TailResult &r)
{
    if (j.state != "running" && j.state != "stopping") return;
    if (r.exit) {
        if (j.dead_at > 0 && !j.exit_read) {
            j.exit_read = true;
            j.exit_have = r.have;
            j.exit_code_read = r.code;
            /* POSIX: the CPU of processes that ended before a poll saw them, as the shim counted it (a job object
             * keeps that count itself) */
            if (r.cpu_s > j.cpu_s) j.cpu_s = r.cpu_s;
        }
        return;
    }
    if (r.offset != j.log_offset) return;                 /* an answer for an offset already moved past */
    if (r.reset) { j.log_offset = 0; return; }
    j.log_offset += r.consumed;
    if (r.final && r.eof) j.log_drained = true;
    if (r.text.empty()) return;
    const std::string &text = r.text;
    scan_status(j, text);
    if (j.external_pid) return;                           /* watchers act on jobs the orchestrator started */
    for (Watch &w : j.watch) {
        if (w.fired || text.find(w.contains) == std::string::npos) continue;
        w.fired = true;
        j.reason = "watch '" + w.contains + "' -> " + w.action;
        if (w.action == "stop") {
            store_.put_touch(j.stop_file);
            if (j.state == "running") { j.state = "stopping"; j.stop_deadline = now_seconds() + cfg_.stop_grace_s * 10; }
        } else if (w.action == "kill_ok") {
            j.watch_ok = true;
            kill_job(j, 0);
        } else if (w.action == "kill_fail") {
            j.watch_fail = true;
            kill_job(j, 1);
        }
        persist(j);
        event(j, "watch:" + w.action);
    }
}

Usage Orchestrator::usage_now()
{
    Usage u;
    double now = now_seconds();
    double counted_sum = 0, outside_sum = 0;
    for (const auto &kv : jobs_) {
        const Job &j = kv.second;
        if (!state_active(j.state)) continue;
        if (job_run_machine(j).empty()) {                 /* a job on another machine (offloaded too) uses that machine's threads */
            double counted = job_counted_threads(j, cfg_, now, envelope_open_);
            counted_sum += counted;
            u.threads_claimed += j.threads;
            if (j.envelope != 1) outside_sum += counted;
            if (j.cpu_cores > 0) u.cores_busy += j.cpu_cores;
            if (j.backfilled) {
                u.backfill_gb += j.mem_gb;
                u.backfill_threads += j.admitted_threads > 0 ? std::min(j.threads, j.admitted_threads) : j.threads;
            }
        }
        const std::vector<std::string> held_slots = job_run_slots(j);    /* its own, and an offloaded run's machine slot */
        for (const auto &s : held_slots) u.slots[s]++;
        for (const auto &s : held_slots) {
            int k = slot_share_of(cfg_, s, j);
            if (k < 0) continue;
            std::vector<int> &v = u.share_running[s];
            if (v.size() < cfg_.slot_shares.at(s).size()) v.resize(cfg_.slot_shares.at(s).size(), 0);
            v[(size_t)k]++;
        }
        const std::string &gpu = !j.gpu_assigned.empty() ? j.gpu_assigned : j.launch_gpu;
        if (!gpu.empty()) {
            u.gpus_busy[gpu] = true; u.gpu_jobs[gpu].push_back(j.id);
            double elapsed = std::max(0.0, (double)time(nullptr) - iso_epoch(j.started));
            double expected = j.meta.num("expected_seconds", 0);
            double eta = -1;
            if (j.progress > 0 && j.progress < 1 && elapsed > 0)
                eta = elapsed * (1-j.progress) / j.progress;
            else if (expected > elapsed) eta = expected - elapsed;
            auto old = u.gpu_available_in_s.find(gpu);
            if (old == u.gpu_available_in_s.end()) u.gpu_available_in_s[gpu] = eta;
            else old->second = old->second < 0 || eta < 0 ? -1 : std::max(old->second, eta);
        }
        if (!gpu.empty() && job_locks_gpu(j, cfg_)) u.gpus_locked[gpu] = j.id;
        u.claims_uncommitted_gb += std::max(0.0, j.mem_gb - j.mem_now_gb);
        u.claimed_uncommitted_gb += std::max(0.0, job_counted_mem_gb(j, cfg_, now) - j.mem_now_gb);
        if (cfg_.mem_growth_guard) {                      /* the one job that can still grow the most */
            double g = job_mem_growth_gb(j, cfg_, now);
            if (g > u.growth_guard_gb) { u.growth_guard_gb = g; u.growth_guard_job = j.id; }
        }
    }
    u.threads = (int)std::ceil(counted_sum - 1e-9);          /* one rounding for the sum, not a thread per job */
    u.threads_outside = (int)std::ceil(outside_sum - 1e-9);
    u.offload_blocked = offload_blocked();
    {   /* each machine's free card memory from a recent good probe (Config::machine_probe_s); stale = unknown */
        double t = now_seconds(), fresh = std::max(120.0, 3 * cfg_.machine_probe_s);
        for (const auto &kv : machine_probes())
            if (kv.second.ok_at > 0 && t - kv.second.ok_at <= fresh && kv.second.gpu_free_gb >= 0)
                u.machine_gpu_free_gb[kv.first] = kv.second.gpu_free_gb;
    }
    return u;
}

void Orchestrator::busy(const std::string &what)
{
    std::lock_guard<std::mutex> g(busy_mu_);
    if (what != busy_what_) busy_since_ = now_seconds();
    busy_what_ = what;
}

bool Orchestrator::admissions_open(double now_epoch)
{
    if (paused_) return false;
    if (hold_until_ > 0 && now_epoch < hold_until_) return false;
    if (hold_until_ > 0) {
        hold_until_ = 0;
        service_event("resumed", "the recovery hold ended");
    }
    return true;
}

void Orchestrator::tick()
{
    if (handing_over_.load()) return;                     /* a new engine takes over: nothing may change any more */
    std::vector<Launch> launches;
    {
        Lock lk(mu_);
        busy("scheduling: job events");
        uint64_t key = 0;
        ProcEvent ev;
        while (proc_next_event(key, ev)) {
            auto it = jobs_.find((int64_t)key);
            if (it == jobs_.end() || ev != PROC_EVENT_MEMORY_LIMIT || it->second.memory_limit_hit) continue;
            it->second.memory_limit_hit = true;
            memory_dirty_ = true;
            persist(it->second);
            event(it->second, "memory_limit");
        }
        double now = now_seconds();
        ProcTable table;
        bool have_table = false;
        /* 1. poll the running jobs: alive, memory, CPU -- no disk. Their logs and the dead ones' exit files are read by the
         * log tail (2), and a dead job ends (3) once those are in: a disk that stops answering holds back only its own
         * jobs' lines and endings, never the scheduler (2026-10-13: a read of job 6208's log on D: held every poll and
         * admission for 341 s through nine RAID controller resets) */
        struct Polled { Job *j; bool polled, alive; uint32_t code; };
        std::vector<Polled> polls;
        for (auto &kv : jobs_) {
            Job &j = kv.second;
            if (j.state != "running" && j.state != "stopping") continue;
            if (j.external_pid) {
                busy("scheduling: adopted job " + std::to_string(j.id));
                if (!have_table) { proc_table(table); have_table = true; }
                bool alive = false;
                uint32_t code = 0;
                bool ok = proc_external_poll(j.external_handle, alive, code) == 0;
                if (ok && alive) {
                    j.mem_now_gb = (double)proc_tree_private(table, j.external_pid) / kGB;
                    j.mem_peak_gb = std::max(j.mem_peak_gb, j.mem_now_gb);
                    job_mem_sample(j, cfg_, now, 0.0);
                } else if (j.dead_at <= 0) {
                    j.dead_at = now;
                }
                polls.push_back(Polled{&j, ok, ok && alive, code});
                continue;
            }
            busy("scheduling: job " + std::to_string(j.id));
            ProcStatus st;
            bool polled = false;
            if (j.shim_tracked) {
                /* supervised through its shim: alive while the shim runs; memory = the shim's tree */
                bool alive = false;
                uint32_t ignored = 0;
                polled = proc_external_poll(j.shim_handle, alive, ignored) == 0;
                st.alive = alive;
                if (polled && alive) {
                    if (!have_table) { proc_table(table); have_table = true; }
                    st.mem_now = st.mem_peak = proc_tree_private(table, j.shim_pid);
                }
            } else {
                polled = proc_poll(j.h, st) == 0;
            }
            if (polled) {
                j.mem_now_gb = (double)st.mem_now / kGB;
                /* a peak the job object saw since the last poll (a shim-tracked job reports its commit as its peak) */
                double peak_since = (double)st.mem_peak / kGB > j.mem_peak_gb ? (double)st.mem_peak / kGB : 0.0;
                if ((double)st.mem_peak / kGB > j.mem_peak_gb) j.status_dirty = true;
                j.mem_peak_gb = std::max(j.mem_peak_gb, (double)st.mem_peak / kGB);
                if (st.alive) job_mem_sample(j, cfg_, now, peak_since);
                if (!j.shim_tracked) {
                    j.cpu_s = st.cpu_seconds;
                    job_cpu_sample(j, cfg_, now);
                }
            }
            bool alive = polled && st.alive;
            if (!alive && j.dead_at <= 0) j.dead_at = now;
            polls.push_back(Polled{&j, polled, alive, 0});
        }
        /* 2. the log tail: logs and exit files on their volumes' readers, at most tail_wait_s */
        busy("scheduling: job logs");
        tail_cycle();
        /* 3. decide: a dead job ends once its exit file and its last lines are in */
        for (Polled &p : polls) {
            Job &j = *p.j;
            if (j.state != "running" && j.state != "stopping") continue;
            bool reading = !j.log_drained || (!j.external_pid && !j.exit_read);
            if (j.external_pid) {
                if (p.alive || reading) continue;
                if (!p.polled) { finish(j, "lost", "the external process can no longer be observed"); continue; }
                j.exit_code = p.code;
                if (p.code == PROC_EXIT_UNKNOWN)       /* POSIX: only a process's parent learns its exit code */
                    finish(j, "succeeded", "the external process ended (its exit code went to its parent, not to the orchestrator)");
                else
                    finish(j, p.code == 0 ? "succeeded" : "failed", "the external process exited " + std::to_string(p.code));
                continue;
            }
            busy("scheduling: job " + std::to_string(j.id));
            if (!p.alive) {
                if (reading) continue;                    /* its exit file or its last lines are still being read */
                uint32_t code = j.exit_code_read;
                bool have = j.exit_have;
                j.exit_code = have ? (int64_t)code : -1;
                if (j.preempted_by && !j.cancel_requested) {
                    std::string why = "pre-empted by job " + std::to_string(j.preempted_by) + ", which locks " +
                                      (j.gpu_assigned.empty() ? std::string("its card") : j.gpu_assigned);
                    finish(j, "cancelled", why);
                    j.preempted_by = 0;
                    requeue_job(j, why + "; back in the queue", false);
                    continue;
                }
                if (have && code == (uint32_t)kOffloadRefused && j.portable && !j.placed.empty() && !j.cancel_requested && !j.watch_ok &&
                    !j.watch_fail) {
                    /* step 1: the runner found this job cannot run there (a path no mirror reaches, a tool without a build):
                     * it runs again here, and is never placed there again; the machine itself is fine */
                    std::string m = j.placed;
                    if (std::find(j.place_refused.begin(), j.place_refused.end(), m) == j.place_refused.end()) j.place_refused.push_back(m);
                    std::string why = "exit 76: its runner found this job cannot run on " + m + " (see its log)";
                    finish(j, "failed", why);
                    requeue_job(j, why + "; back in the queue to run here", false);
                    continue;
                }
                if (have && code == (uint32_t)kOffloadUnreachable && !j.placed.empty() && !j.cancel_requested && !j.watch_ok &&
                    !j.watch_fail) {
                    /* an offloaded run whose machine could not be reached or could not take it (2026-11-03): the machine is
                     * down for offloading a while, and the job runs again here under its id -- its dependents keep waiting
                     * for it, as for a pre-empted run */
                    std::string m = j.placed;
                    mark_machine_down(m, "offloaded job " + std::to_string(j.id) + " could not reach it or it could not take the job (exit 75)");
                    std::string why = "exit 75: " + m + " could not be reached or could not take it (offloaded)";
                    finish(j, "failed", why);
                    requeue_job(j, why + "; back in the queue, to run here while " + m + " is down for offloading", false);
                    continue;
                }
                if (j.cancel_requested) finish(j, "cancelled", j.reason.empty() ? "cancelled" : j.reason);
                else if (j.watch_ok) finish(j, "succeeded", j.reason);
                else if (j.watch_fail) finish(j, "failed", j.reason);
                else if (have && code == 0) finish(j, "succeeded", "exit 0");
                else if (have) finish(j, "failed", "exit " + std::to_string(code) + (j.memory_limit_hit ? " (it reached its memory cap)" : ""));
                else finish(j, "failed", std::string("no exit code (the job was terminated)") + (j.memory_limit_hit ? "; it reached its memory cap" : ""));
                continue;
            }
            if (j.timeout_s > 0 && j.state == "running" && now - j.started_at > j.timeout_s) {
                j.reason = "timeout after " + std::to_string((long long)j.timeout_s) + " s";
                if (!j.stop_file.empty()) {
                    store_.put_touch(j.stop_file);
                    j.state = "stopping";
                    j.stop_deadline = now + cfg_.stop_grace_s;
                } else {
                    j.cancel_requested = true;
                    kill_job(j, 1);
                }
                persist(j);
                event(j, "timeout");
            }
            if (j.state == "stopping" && j.stop_deadline > 0 && now > j.stop_deadline) {
                j.stop_deadline = 0;
                if (!j.preempted_by) j.cancel_requested = true;      /* a pre-empted run is still requeued */
                kill_job(j, 1);
                event(j, "killed after the stop grace");
            }
        }
        busy("scheduling: admission");
        retire_records();
        refresh_memory();
        if (envelope_open_) update_envelope(usage_now(), sys_cores());
        for (auto &kv : jobs_) {                          /* status changes batched by apply_report / scan_status */
            Job &j = kv.second;
            if (j.status_dirty && now - j.status_saved_at >= cfg_.status_save_s) {
                persist(j);
                j.status_saved_at = now;
                j.status_dirty = false;
            }
        }
        std::vector<const Job *> ready;
        for (auto &kv : jobs_) {
            Job &j = kv.second;
            if (j.state != "queued") { j.ready_since = 0; continue; }
            std::string why;
            DepState deps = job_dependencies(j, [this](int64_t id) -> const Job * {
                auto it = jobs_.find(id);
                return it == jobs_.end() ? nullptr : &it->second;
            }, [this](int64_t id) { return archived_state(id); }, next_id_, why);
            if (deps == DepState::blocked) { finish(j, "blocked", why); continue; }
            if (deps == DepState::waiting) { j.ready_since = 0; set_reason(j, why); continue; }
            if (j.memory.mode == "auto" && j.memory_prediction.flag("capped")) {
                j.ready_since = 0;
                set_reason(j, "memory prediction exceeds mem_max_gb; update this waiting job's memory policy to raise the bound or use manual memory");
                continue;
            }
            ready.push_back(&j);
        }
        const double ready_now = (double)time(nullptr);
        const bool admitting = !ready.empty() && admissions_open(ready_now);
        for (const Job *r : ready) note_ready(jobs_[r->id], admitting, ready_now);
        if (admitting) {
            SysMem sm;
            sys_mem(sm);
            Machine m;
            m.commit_free_gb = (double)sm.commit_free / kGB;
            m.commit_total_gb = (double)sm.commit_total / kGB;
            m.cores = admission_cores(cfg_);
            gpu_reserved_.clear();
            refresh_cpu_autopilot(false);                 /* a job submitted since the last refresh asks for its kind's use */
            held_for_waiting_gb_ = 0;
            gpu_first_.clear();
            for (Decision &d : plan_admission(ready, usage_now(), m, cfg_)) {
                Job &j = jobs_[d.id];
                held_for_waiting_gb_ += d.held_gb;
                if (!d.first_for.empty()) gpu_first_[d.id] = d.first_for;
                if (!d.launch && !d.reserves.empty() && d.reason.compare(0, 15, "waiting for gpu") == 0)
                    preempt_for(j, d.reserves, d.reason);
                if (d.launch) {
                    j.backfilled = d.backfill;
                    j.placement = d.placement;
                    launches.push_back(prepare_launch(j, d.gpu, d.machine));
                }
                else set_reason(j, d.reason);
                if (!d.launch && !d.reserves.empty()) gpu_reserved_[d.reserves] = d.id;
            }
        }
        if (ready.empty()) { gpu_reserved_.clear(); held_for_waiting_gb_ = 0; gpu_first_.clear(); }
        publish_snapshot(false);
    }
    for (Launch &l : launches) {
        busy("launching job " + std::to_string(l.id) + " (" + (l.spec.argv.empty() ? std::string("?") : l.spec.argv[0]) + ")");
        run_launch(l);
    }
    if (!launches.empty()) {
        Lock lk(mu_);
        busy("scheduling: recording launches");
        for (Launch &l : launches) complete_launch(l);
        publish_snapshot(true);
    }
    std::lock_guard<std::mutex> g(busy_mu_);
    busy_what_.clear();
    busy_since_ = 0;
    last_tick_end_ = now_seconds();
}

void Orchestrator::run_forever()
{
    for (;;) {
        try {
            tick();
        } catch (const std::exception &e) {
            std::fprintf(stderr, "[orchestrator] tick failed: %s\n", e.what());
        } catch (...) {
            std::fprintf(stderr, "[orchestrator] tick failed\n");
        }
        sys_sleep(cfg_.tick_s);
    }
}

int64_t Orchestrator::submit(const Json &spec, std::string &err, bool *duplicate)
{
    Lock lk(mu_);
    return submit_locked(spec, err, duplicate);
}

int64_t Orchestrator::submit_locked(const Json &spec, std::string &err, bool *duplicate)
{
    if (duplicate) *duplicate = false;
    Job j;
    if (const char *e = job_from_spec(spec, j)) { err = e; return -1; }
    if (j.gpu != "none" && j.gpu != "any") {
        /* a card this machine does not have would wait for ever ("waiting for gpu x"): refused at the door, naming the
         * cards it has (a spec written for another box; 2026-10-10, the machine file) */
        bool known = false;
        std::string names;
        for (const Gpu &g : cfg_.gpus) { if (g.name == j.gpu) known = true; names += (names.empty() ? "" : ", ") + g.name; }
        if (!known) { err = "unknown gpu '" + j.gpu + "' (this machine has " + (names.empty() ? std::string("no cards") : names) + ")"; return -1; }
    }
    if (!j.machine.empty()) {
        /* another machine: one configs\machines.json lists (refused at the door, naming the ones it has), and every job
         * on it holds its slot -- the one limit it has here, so a spec cannot leave it out */
        const RemoteMachine *rm = machines_find(cfg_.machines, j.machine);
        if (!rm) {
            std::string names;
            for (const RemoteMachine &x : cfg_.machines.machines) names += (names.empty() ? "" : ", ") + x.name;
            err = "unknown machine '" + j.machine + "' (" +
                  (!cfg_.machines_error.empty() ? "configs\\machines.json could not be read: " + cfg_.machines_error
                                                : "configs\\machines.json lists " + (names.empty() ? std::string("none") : names)) + ")";
            return -1;
        }
        if (std::find(j.slots.begin(), j.slots.end(), rm->slot) == j.slots.end()) j.slots.push_back(rm->slot);
    }
    if (!j.submit_key.empty()) {
        /* the same key twice is one job: a client that retries after a reply it never got cannot make a second one
         * (2026-10-08: fl_sweep's retries made three copies of each of its jobs while the API was starved) */
        auto k = submit_keys_.find(j.submit_key);
        if (k != submit_keys_.end()) { if (duplicate) *duplicate = true; return k->second; }
    }
    if (j.external_pid) {
        uint64_t created = 0;
        bool alive = false;
        uint32_t code = 0;
        if (proc_external_open(j.external_pid, 0, j.external_handle, created) != 0 ||
            proc_external_poll(j.external_handle, alive, code) != 0 || !alive) {
            proc_external_close(j.external_handle);        /* an exited process can still be opened while handles to it live */
            err = "no running process " + std::to_string(j.external_pid) + " to adopt";
            return -1;
        }
        j.external_created = created;
        /* one process is one claim: adopting it again returns the job that holds it (2026-10-07: a retried adopt made a
         * duplicate 210 GB claim) */
        for (const auto &kv : jobs_) {
            const Job &o = kv.second;
            if (o.external_pid == j.external_pid && o.external_created == created && state_active(o.state)) {
                proc_external_close(j.external_handle);
                if (duplicate) *duplicate = true;
                return o.id;
            }
        }
    }
    j.id = next_id_++;
    j.submitted = now_iso();
    if (j.external_pid) {
        /* already running: it is a fact the admission must count, not a request it may hold back */
        j.state = "running";
        j.started = j.submitted;
        j.started_at = now_seconds();
        j.reason = "external process " + std::to_string(j.external_pid);
        if (!j.log_path.empty()) j.log_offset = tail_offset(j.log_path, 64u << 10);
        /* its GPU is in use from now on (pherc-leads, 2026-10-07: an adopted pro6000 job read busy: false), unless the
         * card is LOCKED by a running lock job or kept for a waiting one (2026-10-08): then the adoption is refused */
        if (j.gpu != "none") {
            Usage u = usage_now();
            std::map<std::string, int64_t> kept = gpu_reservations();
            std::string refused;
            bool open_card = false;
            for (const Gpu &g : cfg_.gpus) {
                if (j.gpu != "any" && j.gpu != g.name) continue;
                auto lk = u.gpus_locked.find(g.name);
                auto rs = kept.find(g.name);
                int64_t by = lk != u.gpus_locked.end() ? lk->second : rs != kept.end() ? rs->second : 0;
                if (by) {
                    const Job &o = jobs_[by];
                    if (refused.empty())
                        refused = g.name + (lk != u.gpus_locked.end() ? " is locked by job " : " is kept for the waiting job ") +
                                  std::to_string(by) + " (" + o.owner + ": " + o.name + ")";
                    continue;
                }
                open_card = true;
                if (j.gpu == "any" && u.gpus_busy[g.name]) continue;
                j.gpu_assigned = g.name;
                break;
            }
            if (j.gpu_assigned.empty() && !open_card) {
                proc_external_close(j.external_handle);
                err = "not adopted: " + refused + "; stop the process, or adopt it with --gpu none if it does not use the card";
                return -1;
            }
        }
    } else {
        j.state = spec.flag("hold", false) ? "held" : "queued";
        j.log_path = cfg_.state_dir + ORCH_SEP "logs" ORCH_SEP + std::to_string(j.id) + ".log";
    }
    if (!j.submit_key.empty()) submit_keys_[j.submit_key] = j.id;
    jobs_[j.id] = j;
    refresh_memory(true);
    Job &k = jobs_[j.id];
    persist(k);
    event(k, k.external_pid ? "adopted" : "submitted");
    return k.id;
}

bool Orchestrator::cancel(int64_t id, std::string &err)
{
    Lock lk(mu_);
    return cancel_locked(id, err);
}

bool Orchestrator::cancel_locked(int64_t id, std::string &err)
{
    auto it = jobs_.find(id);
    if (it == jobs_.end()) { err = "no such job"; return false; }
    Job &j = it->second;
    if (state_final(j.state)) { err = "the job already ended (" + j.state + ")"; return false; }
    if (j.state == "queued" || j.state == "held") { finish(j, "cancelled", "cancelled before it started"); return true; }
    if (state_undecided(j.state)) { finish(j, "cancelled", "cancelled after it was " + j.state + " (" + j.reason + ")"); return true; }
    if (j.external_pid) { finish(j, "cancelled", "released; the orchestrator does not kill a process it did not start"); return true; }
    j.cancel_requested = true;
    j.reason = "cancelled";
    if (j.state == "starting") { event(j, "cancel"); return true; }     /* killed as soon as its launch completes */
    if (j.portable && !j.placed.empty() && !j.placed_stop.empty() && j.state == "running" && cfg_.offload_cancel_grace_s > 0) {
        /* step 1: a placed portable run -- its runner forwards the stop file to the remote run (TERM there) and comes back;
         * killed after the grace if it has not (the remote run then ends by its lease) */
        store_.put_touch(j.placed_stop);
        j.state = "stopping";
        j.stop_deadline = now_seconds() + cfg_.offload_cancel_grace_s;
        j.reason = "cancelled: the remote run is being stopped";
        persist(j);
        event(j, "cancel");
        return true;
    }
    kill_job(j, 1);
    persist(j);
    event(j, "cancel");
    return true;
}

void Orchestrator::preempt_for(const Job &lock, const std::string &card, std::string &reason)
{
    std::vector<Job *> victims;
    std::vector<int64_t> stopping;
    std::string keeps;
    for (auto &kv : jobs_) {
        Job &o = kv.second;
        if (!state_active(o.state) || o.id == lock.id) continue;
        const std::string &g = !o.gpu_assigned.empty() ? o.gpu_assigned : o.launch_gpu;
        if (g != card) continue;
        if (o.priority > lock.priority) {
            if (keeps.empty()) keeps = "job " + std::to_string(o.id) + " has higher priority (" +
                                      std::to_string(o.priority) + ") than this lock job (" + std::to_string(lock.priority) + ")";
            continue;
        }
        if (o.preempted_by) { stopping.push_back(o.id); continue; }
        if (o.external_pid || !o.preemptible || job_locks_gpu(o, cfg_) || o.state != "running") {
            if (keeps.empty())
                keeps = "job " + std::to_string(o.id) + (o.external_pid ? " (adopted)" : job_locks_gpu(o, cfg_) ? " (a lock job)" :
                                                         o.state != "running" ? " (" + o.state + ")" : "") + " on it is not preemptible";
            continue;
        }
        victims.push_back(&o);
    }
    if (!keeps.empty()) { reason += "; " + keeps; return; }       /* stopping the others would not free the card */
    double now = now_seconds();
    for (Job *v : victims) {
        v->preempted_by = lock.id;
        v->reason = "pre-empted by job " + std::to_string(lock.id) + " (" + lock.owner + "), which locks " + card;
        if (!v->stop_file.empty()) {
            store_.put_touch(v->stop_file);
            v->state = "stopping";
            v->stop_deadline = now + cfg_.stop_grace_s;
        } else {
            kill_job(*v, 1);
        }
        persist(*v);
        event(*v, "preempted");
        stopping.push_back(v->id);
    }
    if (!stopping.empty()) {
        reason += "; pre-empting job";
        reason += stopping.size() == 1 ? " " : "s ";
        for (size_t i = 0; i < stopping.size(); i++) reason += (i ? ", " : "") + std::to_string(stopping[i]);
    }
}

/* ---- the machines' probes (2026-11-03, step 0 of "who has the capacity?") ---------------------------------------- */

static std::string machine_probe_command(const RemoteMachine &m)
{
    std::string probe = "nvidia-smi -i " + std::to_string(m.gpu_index) +
        " --query-gpu=memory.free,memory.total,utilization.gpu --format=csv,noheader,nounits 2>/dev/null; echo @@; "
        "cat /proc/loadavg 2>/dev/null; echo @@; nproc 2>/dev/null; echo @@; "
        "awk '/MemAvailable/ {print $2}' /proc/meminfo 2>/dev/null; echo @@; ";
    if (m.gpu_numa_node >= 0)
        probe += "awk '/MemFree/ {print $4}' /sys/devices/system/node/node" +
                 std::to_string(m.gpu_numa_node) + "/meminfo 2>/dev/null; ";
    return probe + "echo @@";
}

int machine_probe_parse(const std::string &text, MachineProbe &p)
{
    std::vector<std::string> sec;
    size_t start = 0;
    for (size_t at; (at = text.find("@@", start)) != std::string::npos; start = at + 2) sec.push_back(trim(text.substr(start, at - start)));
    if (sec.size() < 5) return -1;
    bool card = false;                            /* the card line: ssh's own warnings may come before it */
    size_t ls = 0;
    while (ls <= sec[0].size() && !card) {
        size_t le = sec[0].find('\n', ls);
        std::string line = trim(sec[0].substr(ls, le == std::string::npos ? std::string::npos : le - ls));
        double f = -1, t = -1, u = -1;
        if (std::sscanf(line.c_str(), "%lf, %lf, %lf", &f, &t, &u) == 3 && f >= 0 && t > 0) {
            p.gpu_free_gb = f / 1024.0;
            p.gpu_total_gb = t / 1024.0;
            p.gpu_util_pct = u;
            card = true;
        }
        if (le == std::string::npos) break;
        ls = le + 1;
    }
    if (!card && std::atoi(sec[2].c_str()) <= 0) return -1;
    p.load1 = sec[1].empty() ? -1 : std::atof(sec[1].c_str());
    p.cores = std::atoi(sec[2].c_str());
    p.mem_available_gb = sec[3].empty() ? -1 : std::atof(sec[3].c_str()) / (1024.0 * 1024.0);
    p.gpu_numa_free_gb = sec[4].empty() ? -1 : std::atof(sec[4].c_str()) / (1024.0 * 1024.0);
    return 0;
}

/* one probe of machine m over ssh (BatchMode, its output to a file under out_dir): never under the scheduler lock */
static MachineProbe probe_machine(const RemoteMachine &m, const std::string &out_dir, double timeout_s)
{
    MachineProbe p;
    double t0 = now_seconds();
    std::string out = out_dir + ORCH_SEP + m.name + ".probe";
    sys_remove_file(out);                         /* proc_child_start appends */
    const std::string ssh = m.ssh_client.empty() ? "ssh" : m.ssh_client;
    ProcChild c;
    if (proc_child_start({ssh, "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", m.ssh, machine_probe_command(m)}, out, c) != 0) {
        p.at = now_seconds();
        p.error = "cannot start " + ssh;
        return p;
    }
    uint32_t code = 0;
    bool ended = proc_child_wait(c, timeout_s, &code);
    if (!ended) {
        proc_child_kill(c);
        proc_child_wait(c, 5);
    }
    proc_child_close(c);
    p.at = now_seconds();
    p.latency_s = p.at - t0;
    if (!ended) { p.error = "no answer within " + std::to_string((int)timeout_s) + " s"; return p; }
    std::string text;
    store_read(out, text);
    if (code != 0) { p.error = "ssh exit " + std::to_string(code) + ": " + clip_text(text, 200); return p; }
    if (machine_probe_parse(text, p) != 0) { p.error = "no card in its answer: " + clip_text(text, 200); return p; }
    p.ok = true;
    return p;
}

void Orchestrator::start_machine_prober()
{
    Lock lk(mu_);
    if (machine_prober_ || !(cfg_.machine_probe_s > 0) || cfg_.machines.machines.empty()) return;
    auto s = std::make_shared<MachineProber>();
    s->interval_s = cfg_.machine_probe_s;
    s->timeout_s = cfg_.machine_probe_timeout_s;
    s->machines = cfg_.machines.machines;
    s->out_dir = cfg_.state_dir + ORCH_SEP "probes";
    make_dirs(s->out_dir);
    machine_prober_ = s;
    /* detached and holding its own reference: ssh may hang, and an ending orchestrator never waits for it */
    std::thread([s] {
        for (;;) {
            for (const RemoteMachine &m : s->machines) {
                {
                    std::lock_guard<std::mutex> g(s->mu);
                    if (s->stop) return;
                }
                MachineProbe p = probe_machine(m, s->out_dir, s->timeout_s);
                std::lock_guard<std::mutex> g(s->mu);
                MachineProbe &cur = s->probes[m.name];
                if (p.ok) {
                    p.ok_at = p.at;
                    cur = p;
                } else {                              /* a failed probe keeps the last good measures, counts the failure */
                    cur.ok = false;
                    cur.error = p.error;
                    cur.at = p.at;
                    cur.latency_s = p.latency_s;
                    cur.failures++;
                }
            }
            std::unique_lock<std::mutex> g(s->mu);
            if (s->cv.wait_for(g, std::chrono::milliseconds((long long)(s->interval_s * 1000)), [&s] { return s->stop; })) return;
        }
    }).detach();
}

void Orchestrator::test_machine_probe(const std::string &machine, const MachineProbe &p)
{
    Lock lk(mu_);
    if (!machine_prober_) machine_prober_ = std::make_shared<MachineProber>();   /* a prober without its thread */
    std::lock_guard<std::mutex> g(machine_prober_->mu);
    machine_prober_->probes[machine] = p;
}

std::map<std::string, MachineProbe> Orchestrator::machine_probes()
{
    if (!machine_prober_) return {};
    std::lock_guard<std::mutex> g(machine_prober_->mu);
    return machine_prober_->probes;
}

static double median_of(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    return v.empty() ? -1 : v[v.size() / 2];
}

std::map<std::string, double> machine_speed_factors(const std::map<std::string, std::map<std::string, std::vector<double>>> &history,
                                                    int min_kinds)
{
    std::map<std::string, std::vector<double>> ratios;
    for (const auto &k : history) {
        auto here = k.second.find("");
        if (here == k.second.end() || here->second.empty()) continue;
        double mh = median_of(here->second);
        if (!(mh > 0)) continue;
        for (const auto &m : k.second) {
            if (m.first.empty() || m.second.empty()) continue;
            double mm = median_of(m.second);
            if (mm > 0) ratios[m.first].push_back(mm / mh);
        }
    }
    std::map<std::string, double> out;
    for (auto &r : ratios) if ((int)r.second.size() >= min_kinds) out[r.first] = median_of(r.second);
    return out;
}

std::map<std::string, double> run_estimates_for(const std::map<std::string, std::map<std::string, std::vector<double>>> &history,
                                                const std::string &key, const std::vector<std::string> &machines,
                                                const std::map<std::string, double> &factors)
{
    std::map<std::string, double> out;
    auto it = history.find(key);
    if (it != history.end())
        for (const auto &m : it->second) if (!m.second.empty()) out[m.first] = median_of(m.second);
    for (const std::string &m : machines) {           /* a missing side from the other, through the machine's factor */
        auto f = factors.find(m);
        if (f == factors.end() || !(f->second > 0)) continue;
        if (!out.count(m) && out.count("")) out[m] = out[""] * f->second;
        else if (!out.count("") && out.count(m)) out[""] = out[m] / f->second;
    }
    return out;
}

std::vector<std::string> Orchestrator::runner_argv() const
{
    if (!cfg_.runner.empty()) return cfg_.runner;
#ifdef _WIN32
    std::string py = cfg_.root + ORCH_SEP "python" ORCH_SEP ".venv" ORCH_SEP "Scripts" ORCH_SEP "python.exe";
#else
    std::string py = cfg_.root + ORCH_SEP "python" ORCH_SEP ".venv" ORCH_SEP "bin" ORCH_SEP "python";
#endif
    if (!file_exists(py)) {
#ifdef _WIN32
        py = "python";
#else
        py = "python3";
#endif
    }
    return {py, "-u", cfg_.root + ORCH_SEP "scripts" ORCH_SEP "orchestrator" ORCH_SEP "offload.py", "exec"};
}

Json Orchestrator::run_estimates(const Job &j) const
{
    Json o = Json::object();
    auto it = run_history_.find(j.cpu_key.empty() ? job_cpu_key(j) : j.cpu_key);
    if (it == run_history_.end()) return o;
    for (const auto &kv : it->second) {
        if (kv.second.empty()) continue;
        std::vector<double> v = kv.second;
        std::sort(v.begin(), v.end());
        Json e = Json::object();
        e.set("median_s", Json::number(std::floor(v[v.size() / 2] * 10) / 10));
        e.set("runs", Json::number((double)v.size()));
        o.set(kv.first.empty() ? "here" : kv.first, e);
    }
    return o;
}

/* offloading (2026-11-03): the offload machines that take no offloaded job now -- switched off through the API, down
 * after an offloaded run could not reach them (until the mark expires), or not answering their probes -- and why */
std::map<std::string, std::string> Orchestrator::offload_blocked()
{
    std::map<std::string, std::string> out;
    double now = (double)time(nullptr);
    std::map<std::string, MachineProbe> probes = machine_probes();
    for (const std::string &m : cfg_.offload_machines) {
        auto off = offload_off_.find(m);
        if (off != offload_off_.end()) { out[m] = "offloading to it is switched off (" + off->second + ")"; continue; }
        auto dn = machine_down_.find(m);
        if (dn != machine_down_.end() && dn->second.first > now) {
            out[m] = "down until " + iso_from_epoch(dn->second.first) + " (" + dn->second.second + ")";
            continue;
        }
        auto pr = probes.find(m);
        if (pr != probes.end() && pr->second.failures >= cfg_.machine_probe_failures)
            out[m] = "not answering its probe (" + std::to_string(pr->second.failures) + " in a row: " + pr->second.error + ")";
    }
    return out;
}

void Orchestrator::mark_machine_down(const std::string &machine, const std::string &why)
{
    double until = (double)time(nullptr) + cfg_.offload_down_s;
    machine_down_[machine] = {until, why};
    service_event("machine_down", machine + " takes no offloaded job until " + iso_from_epoch(until) + ": " + why);
}

int Orchestrator::set_offload(const std::string &machine, bool enabled, const std::string &reason, std::string &err)
{
    Lock lk(mu_, std::defer_lock);
    if (!lock_for(lk, cfg_.api_write_wait_s)) { err = "the scheduler is busy; retry"; return 503; }
    if (std::find(cfg_.offload_machines.begin(), cfg_.offload_machines.end(), machine) == cfg_.offload_machines.end()) {
        std::string names;
        for (const std::string &m : cfg_.offload_machines) names += (names.empty() ? "" : ", ") + m;
        err = "'" + machine + "' is not an offload machine (offload_machines: " + (names.empty() ? std::string("none") : names) + ")";
        return 404;
    }
    if (enabled) {
        bool was_off = offload_off_.erase(machine) > 0, was_down = machine_down_.erase(machine) > 0;
        service_event("offload_on", machine + (was_off ? ": switched on" : ": on") + (was_down ? "; its down mark cleared" : "") +
                                        (reason.empty() ? std::string() : " (" + reason + ")"));
    } else {
        offload_off_[machine] = reason.empty() ? std::string("switched off through the API") : reason;
        service_event("offload_off", machine + ": " + offload_off_[machine]);
    }
    snap_dirty_ = true;
    return 0;
}

/* an offload machine's state for the status: on, or off and why, down until when and why */
Json Orchestrator::offload_json(const std::string &machine)
{
    Json o = Json::object();
    auto off = offload_off_.find(machine);
    o.set("enabled", Json::boolean(off == offload_off_.end()));
    if (off != offload_off_.end()) o.set("off_reason", Json::string(off->second));
    auto dn = machine_down_.find(machine);
    if (dn != machine_down_.end() && dn->second.first > (double)time(nullptr)) {
        o.set("down_until", Json::string(iso_from_epoch(dn->second.first)));
        o.set("down_reason", Json::string(dn->second.second));
    }
    std::map<std::string, std::string> blocked = offload_blocked();
    auto b = blocked.find(machine);
    o.set("takes_jobs", Json::boolean(b == blocked.end()));
    if (b != blocked.end()) o.set("why_not", Json::string(b->second));
    return o;
}

std::map<std::string, int64_t> Orchestrator::gpu_reservations()
{
    std::map<std::string, int64_t> out;
    for (const auto &kv : gpu_reserved_) {
        auto it = jobs_.find(kv.second);
        if (it != jobs_.end() && it->second.state == "queued") out[kv.first] = kv.second;
    }
    return out;
}

bool Orchestrator::kill(int64_t id, std::string &err, int *killed)
{
    Lock lk(mu_);
    return kill_locked(id, err, killed);
}

bool Orchestrator::kill_locked(int64_t id, std::string &err, int *killed)
{
    if (killed) *killed = 0;
    auto it = jobs_.find(id);
    if (it == jobs_.end()) { err = "no such job"; return false; }
    Job &j = it->second;
    if (!j.external_pid || !state_active(j.state)) return cancel_locked(id, err);   /* cancel kills what it started */
    int n = proc_kill_tree_checked(j.external_pid, j.external_created, 1);
    if (n < 0) { finish(j, "cancelled", "killed: its process " + std::to_string(j.external_pid) + " had already exited"); return true; }
    if (killed) *killed = n;
    finish(j, "cancelled", "killed: process " + std::to_string(j.external_pid) + " and its children terminated (" +
                               std::to_string(n) + (n == 1 ? " process)" : " processes)"));
    return true;
}

bool Orchestrator::stop(int64_t id, std::string &err)
{
    Lock lk(mu_);
    return stop_locked(id, err);
}

bool Orchestrator::stop_locked(int64_t id, std::string &err)
{
    auto it = jobs_.find(id);
    if (it == jobs_.end()) { err = "no such job"; return false; }
    Job &j = it->second;
    if (j.state != "running") { err = "the job is " + j.state; return false; }
    if (j.stop_file.empty()) { err = "the job has no stop_file; cancel it instead"; return false; }
    store_.put_touch(j.stop_file);
    j.state = "stopping";
    j.reason = "stop requested";
    j.stop_deadline = 0;              /* a requested stop finishes in its own time; cancel to kill */
    persist(j);
    event(j, "stop");
    return true;
}

bool Orchestrator::requeue(int64_t id, const Json &opts, std::string &err)
{
    Lock lk(mu_);
    return requeue_locked(id, opts, err);
}

bool Orchestrator::requeue_locked(int64_t id, const Json &opts, std::string &err)
{
    auto it = jobs_.find(id);
    if (it == jobs_.end()) { err = "no such job"; return false; }
    Job &j = it->second;
    if (j.external_pid) { err = "an adopted process cannot be requeued: the orchestrator does not know its command (adopt its successor)"; return false; }
    if (j.argv.empty()) { err = "the job's command is unknown (its record was rebuilt without one); submit it again"; return false; }
    if (j.state == "succeeded") { err = "the job succeeded; submit it again to run it a second time"; return false; }
    if (!state_ended(j.state)) { err = "the job is " + j.state + "; only a job that ended can be requeued"; return false; }
    if (opts.type == Json::Object) {
        std::vector<int64_t> after = j.after, after_ended = j.after_ended;
        if (const Json *a = opts.get("after")) {
            if (a->type != Json::Array) { err = "after is an array of job ids"; return false; }
            after.clear();
            for (const Json &x : a->a) {
                int64_t d = x.type == Json::Number ? (int64_t)std::llround(x.n) : 0;
                if (d <= 0 || d == id) { err = "after names job ids other than the job itself"; return false; }
                after.push_back(d);
            }
        }
        if (const Json *a = opts.get("after_ended")) {
            if (a->type != Json::Array) { err = "after_ended is an array of job ids"; return false; }
            after_ended.clear();
            for (const Json &x : a->a) {
                int64_t d = x.type == Json::Number ? (int64_t)std::llround(x.n) : 0;
                if (d <= 0 || d == id) { err = "after_ended names job ids other than the job itself"; return false; }
                after_ended.push_back(d);
            }
        }
        double mem = opts.num("mem_gb", j.mem_gb);
        int64_t threads = opts.i64("threads", j.threads);
        if ((opts.get("mem_gb") && opts.get("mem_gb")->type != Json::Number) ||
            !(mem > 0) || !std::isfinite(mem) || mem > 1048576) { err = "mem_gb must be a number in (0, 1048576]"; return false; }
        if (threads < 1 || threads > 4096) { err = "threads must be in [1, 4096]"; return false; }
        if (!j.machine.empty() && mem > kMachineClaimMaxGb) { err = "a job on another machine claims at most 2 GB here (its controller's)"; return false; }
        j.after = after;
        j.after_ended = after_ended;
        j.mem_gb = mem;
        if (!j.placed.empty() && opts.get("mem_gb")) j.placed_local_gb = mem;   /* the next attempt's claim here */
        if (opts.get("mem_gb")) {
            j.mem_requested_gb = mem;
            j.memory.mode = "manual";      /* an explicit requeue --mem is an operator override */
        }
        j.threads = (int)threads;
        j.priority = (int)opts.i64("priority", j.priority);
    }
    std::string why = opts.type == Json::Object ? opts.str("reason") : std::string();
    requeue_job(j, "requeued after it was " + j.state + (why.empty() ? std::string() : ": " + why), opts.type == Json::Object && opts.flag("hold"));
    return true;
}

void Orchestrator::requeue_job(Job &j, const std::string &reason, bool hold)
{
    if (!j.started.empty()) {                             /* it ran: keep that run, start the next */
        JobAttempt a;
        a.attempt = j.attempt;
        a.state = j.state;
        a.reason = j.reason;
        a.started = j.started;
        a.ended = j.ended;
        a.exit_code = j.exit_code;
        a.mem_peak_gb = j.mem_peak_gb;
        a.memory_key = j.memory_history_key;
        a.mem_limit_gb = j.mem_limit_gb;
        a.memory_limit_hit = j.memory_limit_hit;
        a.machine = j.placed;
        j.attempts.push_back(a);
        if (j.attempts.size() > 32) j.attempts.erase(j.attempts.begin());
        j.attempt++;
    }
    if (!j.placed.empty()) {                              /* an offloaded attempt ended: the next is placed anew */
        if (j.placed_local_gb > 0) j.mem_gb = j.placed_local_gb;
        j.placed.clear();
        j.placed_slot.clear();
        j.placed_local_gb = 0;
    }
    j.placed_stop.clear();
    j.placement.clear();
    proc_close(j.h);
    proc_external_close(j.shim_handle);
    j.started.clear();
    j.ended.clear();
    j.exit_code = -1;
    j.gpu_assigned.clear();
    j.launch_gpu.clear();
    j.mem_now_gb = j.mem_peak_gb = j.cpu_s = 0;
    j.mem_hold_gb = -1;
    j.mem_hold_t = j.mem_hold_base_gb = 0;
    j.dead_at = 0;
    j.exit_read = j.exit_have = j.log_drained = false;
    j.exit_code_read = 0;
    j.mem_limit_gb = 0;
    j.memory_history_key.clear();
    j.memory_prediction = Json();
    memory_dirty_ = true;
    j.memory_limit_hit = j.cancel_requested = j.watch_ok = j.watch_fail = false;
    j.started_at = j.stop_deadline = 0;
    for (Watch &w : j.watch) w.fired = false;
    j.job_name.clear();
    j.exit_path.clear();
    j.shim_pid = 0;
    j.shim_created = 0;
    j.shim_tracked = j.adopted = false;
    j.stage.clear();
    j.status_text.clear();
    j.status_time.clear();
    j.progress = -1;
    j.stages.clear();
    j.last_line.clear();
    j.last_line_time.clear();
    j.status_dirty = false;
    j.state = hold ? "held" : "queued";
    j.reason = reason;
    persist(j);
    event(j, "requeued");
    revive_dependents(j.id);
}

/* the jobs blocked behind a requeued one (directly or through other blocked jobs) wait again */
void Orchestrator::revive_dependents(int64_t id)
{
    std::vector<int64_t> frontier{id};
    while (!frontier.empty()) {
        int64_t d = frontier.back();
        frontier.pop_back();
        for (auto &kv : jobs_) {
            Job &k = kv.second;
            if (k.state != "blocked" || std::find(k.after.begin(), k.after.end(), d) == k.after.end()) continue;
            k.state = "queued";
            k.ended.clear();
            k.reason = "waiting for dependencies (job " + std::to_string(id) + " was requeued)";
            persist(k);
            event(k, "requeued");
            frontier.push_back(k.id);
        }
    }
}

void Orchestrator::set_paused(bool p, const std::string &why)
{
    Lock lk(mu_);
    set_paused_locked(p, why);
}

void Orchestrator::set_paused_locked(bool p, const std::string &why)
{
    bool held = hold_until_ > (double)time(nullptr);
    if (p) {
        paused_ = true;
        paused_reason_ = why.empty() ? "paused through the API" : why;
        paused_since_ = now_iso();
    } else {
        paused_ = false;
        paused_reason_.clear();
        paused_since_.clear();
        hold_until_ = 0;                      /* resume also ends a recovery hold */
    }
    service_event(p ? "paused" : "resumed", p ? paused_reason_ : held ? "resumed during the recovery hold" : "");
}

std::string Orchestrator::state_of(int64_t id)
{
    Lock lk(mu_);
    auto it = jobs_.find(id);
    return it == jobs_.end() ? std::string() : it->second.state;
}

bool Orchestrator::flush_files(double timeout_s)
{
    return store_.drain(timeout_s);
}

void Orchestrator::test_hold_lock(double seconds)
{
    Lock lk(mu_);
    busy("selftest: holding the scheduler lock");
    sys_sleep(seconds);
    busy("");
}

void Orchestrator::test_writer_delay(double seconds)
{
    store_.set_test_delay(seconds);
}

Json Orchestrator::job_json(int64_t id, bool &found)
{
    Lock lk(mu_);
    auto it = jobs_.find(id);
    found = it != jobs_.end();
    return found ? job_json_locked(it->second) : Json();
}

Json Orchestrator::job_json_locked(const Job &j)
{
    Json o = job_to_json(j);
    o.set("summary", Json::string(job_summary(j)));
    if (state_active(j.state) && job_run_machine(j).empty() && !j.external_pid) {
        Json c = Json::object();
        c.set("cores", Json::number(j.cpu_cores));
        c.set("p90_cores", Json::number(j.cpu_p90));
        c.set("counted_threads", Json::number(job_counted_threads(j, cfg_, now_seconds(), envelope_open_)));
        c.set("envelope", Json::string(j.envelope == 1 ? "inside" : j.envelope == 0 ? "outside" : "unknown"));
        c.set("admitted_threads", Json::number(j.admitted_threads > 0 ? j.admitted_threads : j.threads));
        c.set("peak_cores", Json::number(j.cpu_peak));
        o.set("cpu", c);
    }
    if (j.state == "queued" || j.state == "held") {
        Json est = run_estimates(j);                      /* its kind's run times here and elsewhere (step 0) */
        if (!est.o.empty()) o.set("run_estimates", est);
    }
    if ((j.state == "queued" || j.state == "held") && j.machine.empty()) {
        Json c = Json::object();
        c.set("key", Json::string(j.cpu_key));
        c.set("request_threads", Json::number(j.cpu_request > 0 ? j.cpu_request : j.threads));
        c.set("learned_runs", Json::number(j.cpu_learned_runs));
        c.set("learned_fraction", Json::number(j.cpu_learned_fraction));
        o.set("cpu", c);
    }
    return o;
}

/* An operator's change of a job's memory claim (user 2026-10-10: "add a general better mechanism to the orch to adjust
 * claims (from the web interface?) of jobs that are misbehaving"; that evening a 21^3 bottom-up held a 200 GB claim
 * while it used 77, and the record had to be edited by hand during a handover). Body {mem_gb, reason, by}.
 *   - A WAITING job (queued, held): the claim becomes its manual claim (automatic sizing would overwrite it at
 *     admission; requeue --mem does the same).
 *   - A RUNNING job (running, stopping): the claim changes for the rest of its attempt, and admission counts it on the
 *     next tick. Its memory policy stays (a requeue re-predicts an automatic job); a manual job's requested claim
 *     follows, so a requeue keeps the operator's number. A HARD-CAPPED job's job object gets the new cap (the claim +
 *     mem_cap_margin), never below what the job commits now plus 5% and 0.25 GB: a cap under its commit would fail
 *     its next allocation. An adopted process has no cap; a job followed through its shim keeps the cap it has.
 *   - Starting and ended jobs refuse (retry, or requeue --mem).
 * Every change is kept in the record (claim_changes, at most 16) and journalled with the whole record (claim_changed),
 * so a restart and a handover keep it. */
int Orchestrator::set_claim_locked(Job &j, const Json &body, Json &out, std::string &err)
{
    bool waiting = j.state == "queued" || j.state == "held";
    if (j.state == "starting") { err = "the job is starting; retry in a moment"; return 409; }
    if (!waiting && j.state != "running" && j.state != "stopping") {
        err = "the job is " + j.state + "; only a waiting or running job's claim can change (requeue --mem sets the next run's)";
        return 409;
    }
    if (body.type != Json::Object) { err = "provide {\"mem_gb\": GB, \"reason\": text, \"by\": name}"; return 400; }
    const Json *v = body.get("mem_gb");
    if (!v || v->type != Json::Number || !std::isfinite(v->n) || !(v->n > 0) || v->n > 1048576) {
        err = "mem_gb must be a number in (0, 1048576]";
        return 400;
    }
    if (!j.machine.empty() && v->n > kMachineClaimMaxGb) {
        err = "a job on another machine claims at most 2 GB here (its controller's): it is admitted without waiting for memory";
        return 400;
    }
    if (!waiting && !j.placed.empty() && v->n > kOffloadClaimMaxGb) {
        err = "this run is offloaded to " + j.placed + ": its claim here is its controller's, at most 64 GB";
        return 400;
    }
    const Json *by_field = body.get("by"), *why_field = body.get("reason");
    if ((by_field && by_field->type != Json::String) || (why_field && why_field->type != Json::String)) {
        err = "by and reason are text";
        return 400;
    }
    std::string by = body.str("by"), why = body.str("reason");
    if (by.size() > 128 || why.size() > 2000) { err = "by is at most 128 characters and reason at most 2000"; return 400; }
    double gb = v->n, from = j.mem_gb, cap_gb = 0;
    std::string warning;
    if (!waiting && j.mem_cap && !j.external_pid) {
        if (j.shim_tracked || !j.h.job) {
            warning = "the hard cap stays at " + human_gb(j.mem_limit_gb) + ": the job is followed through its shim and its job object is not open";
        } else {
            uint64_t cap = (uint64_t)(gb * (1 + cfg_.mem_cap_margin) * kGB);
            ProcStatus st;
            double now_gb = proc_poll(j.h, st) == 0 ? (double)st.mem_now / kGB : j.mem_now_gb;
            double floor_gb = now_gb * 1.05 + 0.25;
            if ((double)cap / kGB < floor_gb) {
                err = "the job is hard-capped and commits " + human_gb(now_gb) + " now: a cap of " + human_gb((double)cap / kGB) +
                      " (the claim + " + std::to_string((int)std::lround(cfg_.mem_cap_margin * 100)) +
                      "%) would fail its next allocation; give it a claim of at least " + human_gb(floor_gb / (1 + cfg_.mem_cap_margin));
                return 409;
            }
            if (proc_set_mem_limit(j.h, cap, err) != 0) return 500;
            uint64_t applied = 0;
            if (proc_mem_limit(j.h, applied) != 0 || !applied) applied = cap;
            j.mem_limit_gb = (double)applied / kGB;
            cap_gb = j.mem_limit_gb;
        }
    }
    j.mem_gb = gb;
    if (waiting) { j.memory.mode = "manual"; j.mem_requested_gb = gb; }
    else if (j.memory.mode == "manual" && j.placed.empty()) j.mem_requested_gb = gb;   /* an offloaded run's claim is its controller's */
    ClaimChange c;
    c.time = now_iso();
    c.by = by;
    c.reason = why;
    c.state = j.state;
    c.attempt = j.attempt;
    c.from_gb = from;
    c.to_gb = gb;
    c.cap_gb = cap_gb;
    j.claim_changes.push_back(c);
    if (j.claim_changes.size() > 16) j.claim_changes.erase(j.claim_changes.begin());
    memory_dirty_ = true;
    persist(j);
    event(j, "claim_changed");
    out = job_json_locked(j);
    out.set("claim_from_gb", Json::number(from));
    if (!warning.empty()) out.set("warning", Json::string(warning));
    return 200;
}

double Orchestrator::test_job_cap_gb(int64_t id)
{
    Lock lk(mu_);
    auto it = jobs_.find(id);
    uint64_t bytes = 0;
    if (it == jobs_.end() || proc_mem_limit(it->second.h, bytes) != 0) return -1;
    return (double)bytes / kGB;
}

Json Orchestrator::list_entry(const Job &j)
{
    Json s = Json::object();
    s.set("id", Json::number((double)j.id));
    s.set("name", Json::string(j.name));
    s.set("owner", Json::string(j.owner));
    s.set("state", Json::string(j.state));
    s.set("reason", Json::string(j.reason));
    s.set("priority", Json::number(j.priority));
    s.set("mem_gb", Json::number(j.mem_gb));
    if (j.memory_prediction.type == Json::Object) s.set("memory_prediction", j.memory_prediction);
    if (j.mem_cap && !j.external_pid) s.set("mem_cap", Json::boolean(true));
    if (j.mem_limit_gb > 0) s.set("mem_limit_gb", Json::number(j.mem_limit_gb));
    if (!j.claim_changes.empty()) {                       /* the latest operator change: the dashboard marks the claim */
        const ClaimChange &c = j.claim_changes.back();
        Json x = Json::object();
        x.set("time", Json::string(c.time));
        x.set("by", Json::string(c.by));
        x.set("from_gb", Json::number(c.from_gb));
        x.set("to_gb", Json::number(c.to_gb));
        s.set("claim_changed", x);
    }
    s.set("mem_now_gb", Json::number(j.mem_now_gb));
    s.set("mem_peak_gb", Json::number(j.mem_peak_gb));
    s.set("threads", Json::number(j.threads));
    s.set("submitted", Json::string(j.submitted));
    s.set("started", Json::string(j.started));
    s.set("ended", Json::string(j.ended));
    s.set("exit_code", Json::number((double)j.exit_code));
    s.set("tags", str_array(j.tags));
    s.set("gpu", Json::string(!j.gpu_assigned.empty() ? j.gpu_assigned :
                             j.gpu == "none" || (j.gpu_fallback && !j.started.empty()) ? "" : j.gpu));
    s.set("slots", str_array(job_run_slots(j)));
    if (!j.machine.empty()) s.set("machine", Json::string(j.machine));
    if (!j.placed.empty()) s.set("placed", Json::string(j.placed));
    if (j.offload) s.set("offload", Json::boolean(true));
    if (j.portable) s.set("portable", Json::boolean(true));
    if (!j.placement.empty()) s.set("placement", Json::string(j.placement));
    if (job_interactive(j, cfg_)) s.set("interactive", Json::boolean(true));
    if (job_locks_gpu(j, cfg_)) s.set("gpu_lock", Json::boolean(true));
    if (j.preemptible) s.set("preemptible", Json::boolean(true));
    if (j.external_pid) s.set("pid", Json::number(j.external_pid));
    s.set("stage", Json::string(j.stage));
    s.set("status", Json::string(j.status_text));
    s.set("progress", Json::number(j.progress));
    s.set("status_time", Json::string(j.status_time));
    s.set("last_line", Json::string(j.last_line));
    s.set("attempt", Json::number(j.attempt));
    s.set("summary", Json::string(job_summary(j)));
    if (state_active(j.state) && job_run_machine(j).empty() && !j.external_pid) {
        s.set("threads_counted", Json::number(job_counted_threads(j, cfg_, now_seconds(), envelope_open_)));
        s.set("cpu_cores", Json::number(j.cpu_cores));
    }
    if ((j.state == "queued" || j.state == "held") && j.machine.empty())
        s.set("threads_request", Json::number(j.cpu_request > 0 ? j.cpu_request : j.threads));
    return s;
}

Json Orchestrator::health_json()
{
    Json h = Json::object();
    double now = now_seconds();
    {
        std::lock_guard<std::mutex> g(busy_mu_);
        h.set("busy", Json::string(busy_what_));
        h.set("busy_for_s", Json::number(busy_what_.empty() ? 0 : std::floor((now - busy_since_) * 10) / 10));
        h.set("tick_age_s", Json::number(last_tick_end_ > 0 ? std::floor((now - last_tick_end_) * 10) / 10 : -1));
    }
    {   /* the log tail's readers: requests in their pass, and how long the pass has run when it is still reading */
        std::lock_guard<std::mutex> g(tail_mu_);
        Json t = Json::array();
        for (const auto &w : tail_workers_) {
            Json x = Json::object();
            x.set("volume", Json::string(w->volume.empty() ? "(relative)" : w->volume));
            x.set("requests", Json::number((double)w->wanted.size()));
            x.set("behind_s", Json::number(w->busy_since > 0 ? std::floor((now - w->busy_since) * 10) / 10 : 0));
            t.push(x);
        }
        h.set("log_readers", t);
    }
    StoreHealth s = store_.health();
    Json w = Json::object();
    w.set("backlog", Json::number((double)s.backlog));
    w.set("oldest_s", Json::number(std::floor(s.oldest_s * 10) / 10));
    w.set("last_ms", Json::number(std::floor(s.last_ms)));
    w.set("slowest_ms", Json::number(std::floor(s.slowest_ms)));
    w.set("slowest", Json::string(s.slowest_what));
    w.set("writes", Json::number((double)s.writes));
    w.set("failures", Json::number((double)s.failures));
    w.set("last_error", Json::string(s.last_error));
    h.set("writer", w);
    return h;
}

/* the cards (2026-10-16; the user: "Why do we have jobs waiting for the pro6000 when I can't figure out what's running on
 * the pro6000?" -- the card said only "busy"): per card the jobs on it (who, since when, and whether one of its processes
 * has the card open: on_card, null while the driver's list is not known), the jobs waiting for it in admission order
 * (the next job an idle card goes first for is marked), and the card's live load (Config::gpu_sample_s) */
Json Orchestrator::gpus_json(const Usage &u)
{
    Json gpus = Json::array();
    std::map<std::string, int64_t> kept = gpu_reservations();
    double now = now_seconds();
    std::map<std::string, GpuLoad> load;
    double sampled_at = 0;
    if (gpu_sampler_) {
        std::lock_guard<std::mutex> g(gpu_sampler_->mu);
        load = gpu_sampler_->load;
        sampled_at = gpu_sampler_->sampled_at;
    }
    std::vector<const Job *> waiting;                 /* queued local GPU jobs in admission order */
    for (const auto &kv : jobs_)
        if (kv.second.state == "queued" && kv.second.gpu != "none" && kv.second.machine.empty()) waiting.push_back(&kv.second);
    std::stable_sort(waiting.begin(), waiting.end(), [this](const Job *a, const Job *b) {
        bool fa = gpu_first_.count(a->id) > 0, fb = gpu_first_.count(b->id) > 0;
        if (fa != fb) return fa;
        if (a->priority != b->priority) return a->priority > b->priority;
        bool la = job_locks_gpu(*a, cfg_), lb = job_locks_gpu(*b, cfg_);
        if (la != lb) return la;
        return a->id < b->id;
    });
    /* a job's processes, read at most every few seconds: its job object, else the tree of its process (adopted) or shim */
    auto pids_of = [&](Job &j) -> const std::vector<uint32_t> & {
        auto &c = gpu_job_pids_[j.id];
        if (c.first > 0 && now - c.first < std::max(2.0, cfg_.gpu_sample_s)) return c.second;
        c.first = now;
        c.second.clear();
        if (j.h.job) proc_job_pids(j.h, c.second);
        else if (uint32_t root = j.external_pid ? j.external_pid : j.shim_pid) {
            ProcTable t;
            if (proc_table(t) == 0) c.second = proc_tree_pids(t, root);
        }
        return c.second;
    };
    std::set<int64_t> on_cards;
    for (const Gpu &g : cfg_.gpus) {
        Json x = Json::object();
        x.set("name", Json::string(g.name));
        x.set("index", Json::number(g.index));
        auto busy = u.gpus_busy.find(g.name);
        x.set("busy", Json::boolean(busy != u.gpus_busy.end() && busy->second));
        auto lk = u.gpus_locked.find(g.name);
        if (lk != u.gpus_locked.end()) x.set("locked_by", Json::number((double)lk->second));
        auto rs = kept.find(g.name);
        if (rs != kept.end()) x.set("reserved_for", Json::number((double)rs->second));
        auto ld = load.find(g.name);
        const GpuLoad *gl = ld != load.end() ? &ld->second : nullptr;
        Json on = Json::array();
        auto gj = u.gpu_jobs.find(g.name);
        if (gj != u.gpu_jobs.end())
            for (int64_t id : gj->second) {
                auto it = jobs_.find(id);
                if (it == jobs_.end()) continue;
                Job &j = it->second;
                on_cards.insert(j.id);
                Json e = Json::object();
                e.set("id", Json::number((double)j.id));
                e.set("name", Json::string(j.name));
                e.set("owner", Json::string(j.owner));
                e.set("state", Json::string(j.state));
                e.set("priority", Json::number(j.priority));
                e.set("started", Json::string(j.started));
                if (j.external_pid) e.set("pid", Json::number(j.external_pid));
                if (gl && gl->ok && gl->compute_pids_ok) {
                    const std::vector<uint32_t> &pids = pids_of(j);
                    bool has = false;
                    for (uint32_t p : pids) has = has || std::find(gl->compute_pids.begin(), gl->compute_pids.end(), p) != gl->compute_pids.end();
                    e.set("on_card", pids.empty() ? Json() : Json::boolean(has));
                } else e.set("on_card", Json());
                on.push(e);
            }
        x.set("jobs", on);
        Json wait = Json::array();
        int count = 0;
        for (const Job *q : waiting) {
            if (q->gpu != "any" && q->gpu != g.name) continue;
            if (count++ >= 8) continue;
            Json e = Json::object();
            e.set("id", Json::number((double)q->id));
            e.set("name", Json::string(q->name));
            e.set("owner", Json::string(q->owner));
            e.set("priority", Json::number(q->priority));
            e.set("gpu", Json::string(q->gpu));
            e.set("reason", Json::string(q->reason));
            auto f = gpu_first_.find(q->id);
            if (f != gpu_first_.end() && f->second == g.name) {
                e.set("next", Json::boolean(true));
                x.set("next_job", Json::number((double)q->id));
            }
            wait.push(e);
        }
        x.set("waiting", wait);
        x.set("waiting_count", Json::number(count));
        if (gpu_sampler_) {
            Json c = Json::object();
            c.set("ok", Json::boolean(gl && gl->ok));
            if (gl && gl->ok) {
                c.set("util_pct", Json::number(gl->util_pct));
                c.set("mem_util_pct", Json::number(gl->mem_util_pct));
                c.set("mem_used_gb", Json::number(std::floor(gl->mem_used_gb * 100) / 100));
                c.set("mem_total_gb", Json::number(std::floor(gl->mem_total_gb * 100) / 100));
                if (gl->compute_pids_ok) c.set("compute_processes", Json::number((double)gl->compute_pids.size()));
            } else c.set("error", Json::string(gl ? gl->error : std::string("no sample yet")));
            c.set("age_s", Json::number(sampled_at > 0 ? std::floor((now - sampled_at) * 10) / 10 : -1));
            x.set("card", c);
        }
        gpus.push(x);
    }
    for (auto it = gpu_job_pids_.begin(); it != gpu_job_pids_.end();) {
        if (on_cards.count(it->first)) ++it;
        else it = gpu_job_pids_.erase(it);
    }
    return gpus;
}

void Orchestrator::start_gpu_sampler()
{
    Lock lk(mu_);
    if (gpu_sampler_ || !(cfg_.gpu_sample_s > 0) || cfg_.gpus.empty()) return;
    auto s = std::make_shared<GpuSampler>();
    s->interval_s = cfg_.gpu_sample_s;
    s->cards = cfg_.gpus;
    gpu_sampler_ = s;
    /* detached and holding its own reference: the driver may be slow to answer, and an ending orchestrator never waits */
    std::thread([s] {
        for (;;) {
            std::map<std::string, GpuLoad> load;
            for (const Gpu &g : s->cards) gpu_load(g.uuid, g.index, load[g.name]);
            std::unique_lock<std::mutex> g(s->mu);
            s->load = load;
            s->sampled_at = now_seconds();
            if (s->cv.wait_for(g, std::chrono::milliseconds((long long)(s->interval_s * 1000)), [&s] { return s->stop; })) return;
        }
    }).detach();
}

void Orchestrator::test_gpu_load(const std::string &card, const GpuLoad &load)
{
    Lock lk(mu_);
    if (!gpu_sampler_) gpu_sampler_ = std::make_shared<GpuSampler>();      /* a sampler without its thread */
    std::lock_guard<std::mutex> g(gpu_sampler_->mu);
    gpu_sampler_->load[card] = load;
    gpu_sampler_->sampled_at = now_seconds();
}

Json Orchestrator::status()
{
    Lock lk(mu_);
    return status_locked();
}

Json Orchestrator::status_locked()
{
    SysMem sm;
    sys_mem(sm);
    Usage u = usage_now();
    int cores = sys_cores();
    double now_epoch = (double)time(nullptr);
    bool hold = !paused_ && hold_until_ > now_epoch;
    Json o = Json::object();
    o.set("service", Json::string("vesuvius-orchestrator"));
    o.set("paused", Json::boolean(paused_ || hold));
    if (paused_) {
        o.set("paused_reason", Json::string(paused_reason_.empty() ? std::string("paused") : paused_reason_));
        o.set("paused_since", Json::string(paused_since_));
    } else if (hold) {
        o.set("paused_reason", Json::string("recovery hold after a reboot: admissions resume at " + iso_from_epoch(hold_until_) +
                                            " (resume starts them now; pause keeps holding)"));
        o.set("hold_until", Json::string(iso_from_epoch(hold_until_)));
    }
    o.set("uptime_s", Json::number(std::floor(now_seconds() - started_)));
    Json mem = Json::object();
    mem.set("commit_total_gb", Json::number((double)sm.commit_total / kGB));
    mem.set("commit_free_gb", Json::number((double)sm.commit_free / kGB));
    mem.set("phys_total_gb", Json::number((double)sm.phys_total / kGB));
    mem.set("phys_free_gb", Json::number((double)sm.phys_free / kGB));
    mem.set("reserve_gb", Json::number(cfg_.memory_reserve_gb));
    mem.set("cap_margin", Json::number(cfg_.mem_cap_margin));
    mem.set("cap_kind", Json::string(proc_caps().hard_cap ? "hard" : "polled"));   /* polled (POSIX): over its cap, a job is killed */
    mem.set("claimed_uncommitted_gb", Json::number(u.claimed_uncommitted_gb));
    mem.set("admission", Json::string(cfg_.mem_admission));
    mem.set("claims_uncommitted_gb", Json::number(u.claims_uncommitted_gb));
    mem.set("measured_headroom_gb", Json::number(u.claims_uncommitted_gb - u.claimed_uncommitted_gb));
    bool valve = mem_valve_open((double)sm.commit_free / kGB, cfg_);
    mem.set("decay_s", Json::number(cfg_.mem_decay_s));
    mem.set("valve", Json::boolean(valve));
    mem.set("held_for_waiting_gb", Json::number(held_for_waiting_gb_));
    double guard = cfg_.mem_growth_guard && !valve ? u.growth_guard_gb : 0.0;    /* as plan_admission counts it */
    mem.set("growth_guard", Json::boolean(cfg_.mem_growth_guard));
    mem.set("growth_guard_gb", Json::number(guard));
    if (guard > 0) mem.set("growth_guard_job", Json::number((double)u.growth_guard_job));
    mem.set("available_gb", Json::number((double)sm.commit_free / kGB - cfg_.memory_reserve_gb -
                                         (valve ? std::max(u.claimed_uncommitted_gb, u.claims_uncommitted_gb) : u.claimed_uncommitted_gb) - guard));
    o.set("memory", mem);
    Json cpu = Json::object();
    int admitted_cores = admission_cores(cfg_);         /* the envelope below caps the machine's own cycles */
    cpu.set("cores", Json::number(admitted_cores));
    cpu.set("cap_threads", Json::number(std::max(1, (int)std::floor(admitted_cores * cfg_.cpu_fraction))));
    cpu.set("threads_used", Json::number(u.threads));
    cpu.set("admission", Json::string(cfg_.cpu_admission));
    cpu.set("threads_claimed", Json::number(u.threads_claimed));
    cpu.set("cores_busy", Json::number(u.cores_busy));
    {
        int queued_claimed = 0, queued_requested = 0;
        for (const auto &kv : jobs_) {
            const Job &q = kv.second;
            if ((q.state != "queued" && q.state != "held") || !q.machine.empty()) continue;
            queued_claimed += q.threads;
            queued_requested += q.cpu_request > 0 ? q.cpu_request : q.threads;
        }
        cpu.set("autopilot", Json::boolean(cfg_.cpu_autopilot && cfg_.cpu_admission == "measured"));
        cpu.set("autopilot_keys", Json::number((double)cpu_fractions_.size()));
        cpu.set("queued_threads_claimed", Json::number(queued_claimed));
        cpu.set("queued_threads_requested", Json::number(queued_requested));
    }
    {
        Json b = Json::object();
        b.set("on", Json::boolean(cfg_.backfill_max_gb > 0));
        b.set("max_gb", Json::number(cfg_.backfill_max_gb));
        b.set("max_threads", Json::number(cfg_.backfill_max_threads));
        b.set("pool_gb", Json::number(cfg_.backfill_pool_gb));
        b.set("pool_threads", Json::number(cfg_.backfill_pool_threads));
        b.set("used_gb", Json::number(u.backfill_gb));
        b.set("used_threads", Json::number(u.backfill_threads));
        o.set("backfill", b);
    }
    if (cfg_.cpu_admission == "measured") {
        cpu.set("headroom_threads", Json::number(cfg_.cpu_headroom_threads));
        Json envelope_js = Json::object();
        envelope_js.set("open", Json::boolean(envelope_open_));
        envelope_js.set("name", Json::string(envelope_name_));
        envelope_js.set("cap_threads", Json::number(envelope_open_ ? proc_envelope_threads(cores) : -1));
        envelope_js.set("outside_claims", Json::number(u.threads_outside));
        if (!envelope_error_.empty()) envelope_js.set("error", Json::string(envelope_error_));
        cpu.set("envelope", envelope_js);
    }
    Json records_js = Json::object();
    records_js.set("held", Json::number((double)jobs_.size()));
    records_js.set("max_records", Json::number(cfg_.max_records));
    records_js.set("archived_by_this_serve", Json::number((double)archived_records_));
    o.set("records", records_js);
    o.set("cpu", cpu);
    Json slots = Json::object();
    for (const auto &kv : cfg_.slots) {
        Json s = Json::object();
        s.set("capacity", Json::number(kv.second));
        s.set("used", Json::number(u.slots.count(kv.first) ? u.slots[kv.first] : 0));
        auto ie = cfg_.slot_interactive_extra.find(kv.first);
        if (ie != cfg_.slot_interactive_extra.end()) s.set("interactive_extra", Json::number(ie->second));
        auto sh = cfg_.slot_shares.find(kv.first);
        if (sh != cfg_.slot_shares.end()) {
            Json arr = Json::array();
            auto run = u.share_running.find(kv.first);
            for (size_t k = 0; k < sh->second.size(); k++) {
                Json e = Json::object();
                if (!sh->second[k].owner_prefix.empty()) e.set("owner_prefix", Json::string(sh->second[k].owner_prefix));
                if (!sh->second[k].tag.empty()) e.set("tag", Json::string(sh->second[k].tag));
                e.set("share", Json::number(sh->second[k].share));
                e.set("running", Json::number(run != u.share_running.end() && k < run->second.size() ? run->second[k] : 0));
                arr.push(e);
            }
            s.set("shares", arr);
        }
        slots.set(kv.first, s);
    }
    o.set("slots", slots);
    o.set("gpus", gpus_json(u));
    {
        Json gf = Json::object();
        gf.set("on", Json::boolean(cfg_.gpu_first_max_gb > 0));
        gf.set("max_gb", Json::number(cfg_.gpu_first_max_gb));
        gf.set("max_threads", Json::number(cfg_.gpu_first_max_threads));
        gf.set("sample_s", Json::number(gpu_sampler_ ? cfg_.gpu_sample_s : 0));
        o.set("gpu_first", gf);
    }
    /* the other machines (configs\machines.json): each one's slot and how many of its jobs run */
    Json machines = Json::array();
    for (const RemoteMachine &rm : cfg_.machines.machines) {
        Json x = Json::object();
        x.set("name", Json::string(rm.name));
        x.set("ssh", Json::string(rm.ssh));
        if (!rm.bin_dir.empty()) x.set("bin_dir", Json::string(rm.bin_dir));
        x.set("arch", Json::string(rm.arch));
        x.set("gpus", str_array(rm.gpus));
        x.set("slot", Json::string(rm.slot));
        auto cap = cfg_.slots.find(rm.slot);
        x.set("capacity", Json::number(cap == cfg_.slots.end() ? 1 : cap->second));
        x.set("used", Json::number(u.slots.count(rm.slot) ? u.slots[rm.slot] : 0));
        auto extra = cfg_.slot_interactive_extra.find(rm.slot);
        if (extra != cfg_.slot_interactive_extra.end()) x.set("interactive_extra", Json::number(extra->second));
        {   /* its latest probe (Config::machine_probe_s) and the kinds with run times there */
            std::map<std::string, MachineProbe> probes = machine_probes();
            auto pr = probes.find(rm.name);
            if (pr != probes.end()) {
                const MachineProbe &mp = pr->second;
                Json pj = Json::object();
                double t = now_seconds();
                pj.set("ok", Json::boolean(mp.ok));
                pj.set("age_s", Json::number(mp.at > 0 ? std::floor((t - mp.at) * 10) / 10 : -1));
                pj.set("latency_s", Json::number(std::floor(mp.latency_s * 100) / 100));
                pj.set("failures", Json::number(mp.failures));
                if (!mp.error.empty() && !mp.ok) pj.set("error", Json::string(mp.error));
                if (mp.ok_at > 0) {
                    pj.set("good_age_s", Json::number(std::floor((t - mp.ok_at) * 10) / 10));
                    pj.set("gpu_free_gb", Json::number(std::floor(mp.gpu_free_gb * 10) / 10));
                    pj.set("gpu_total_gb", Json::number(std::floor(mp.gpu_total_gb * 10) / 10));
                    pj.set("gpu_util_pct", Json::number(mp.gpu_util_pct));
                    pj.set("load1", Json::number(mp.load1));
                    pj.set("cores", Json::number(mp.cores));
                    pj.set("mem_available_gb", Json::number(std::floor(mp.mem_available_gb * 10) / 10));
                    if (mp.gpu_numa_free_gb >= 0) pj.set("gpu_numa_free_gb", Json::number(std::floor(mp.gpu_numa_free_gb * 10) / 10));
                }
                x.set("probe", pj);
            }
            int kinds = 0;
            for (const auto &h : run_history_) if (h.second.count(rm.name)) kinds++;
            x.set("history_kinds", Json::number(kinds));
        }
        if (std::find(cfg_.offload_machines.begin(), cfg_.offload_machines.end(), rm.name) != cfg_.offload_machines.end()) {
            Json off = offload_json(rm.name);
            int offloaded = 0;                            /* its jobs that were offloaded to it (not machine jobs) */
            for (const auto &kv : jobs_) if (state_active(kv.second.state) && kv.second.placed == rm.name) offloaded++;
            off.set("running", Json::number(offloaded));
            x.set("offload", off);
        }
        machines.push(x);
    }
    o.set("machines", machines);
    {   /* offloading and interactive jobs (2026-11-03) */
        Json off = Json::object();
        off.set("machines", str_array(cfg_.offload_machines));
        off.set("down_s", Json::number(cfg_.offload_down_s));
        off.set("interactive_owners", str_array(cfg_.interactive_owners));
        Json extra = Json::object();
        for (const auto &kv : cfg_.slot_interactive_extra) extra.set(kv.first, Json::number(kv.second));
        off.set("slot_interactive_extra", extra);
        o.set("offload", off);
    }
    if (!cfg_.machines.path.empty()) o.set("machines_source", Json::string(cfg_.machines.path));
    if (!cfg_.machines_error.empty()) o.set("machines_error", Json::string(cfg_.machines_error));
    Json counts = Json::object();
    std::map<std::string, int> c;
    for (const auto &kv : jobs_) c[kv.second.state]++;
    for (const auto &kv : c) counts.set(kv.first, Json::number(kv.second));
    o.set("jobs", counts);
    {
        std::lock_guard<std::mutex> g(ev_mu_);
        o.set("event_seq", Json::number((double)event_seq_));
    }
    o.set("next_id", Json::number((double)next_id_));
    o.set("boot", Json::string(iso_from_epoch(boot_epoch_)));
    o.set("health", health_json());
    o.set("recovery", recovery_);
    return o;
}

/* the API's copy of the jobs and the status, for when the scheduler lock is busy: rebuilt at most once a second while
 * things change and every two seconds regardless (the summaries' durations move) */
void Orchestrator::publish_snapshot(bool force)
{
    double now = now_seconds();
    if (!force && !(snap_dirty_ && now - snap_built_ >= 1.0) && now - snap_built_ < 2.0) return;
    auto s = std::make_shared<Snapshot>();
    s->built = now;
    s->status = status_locked();
    for (auto it = jobs_.rbegin(); it != jobs_.rend(); ++it) {
        s->list.push_back(list_entry(it->second));
        s->full[it->first] = job_json_locked(it->second);
    }
    {
        std::lock_guard<std::mutex> g(snap_mu_);
        snap_ = s;
    }
    snap_built_ = now;
    snap_dirty_ = false;
}

Json Orchestrator::events_since(int64_t seq, double wait_s)
{
    std::unique_lock<std::mutex> lk(ev_mu_);
    /* a seq from before the journal and the state file were reset: everything kept, and a flag so the client knows */
    bool reset = seq > event_seq_;
    if (reset) seq = 0;
    if (!reset && event_seq_ <= seq && wait_s > 0)
        ev_cv_.wait_for(lk, std::chrono::milliseconds((long long)(wait_s * 1000)), [&] { return event_seq_ > seq; });
    Json out = Json::object();
    out.set("seq", Json::number((double)event_seq_));
    if (reset) out.set("reset", Json::boolean(true));
    Json list = Json::array();
    for (const Json &e : events_) if (e.i64("seq") > seq) list.push(e);
    out.set("events", list);
    return out;
}

static HttpResponse json_reply(const Json &j, int status = 200)
{
    HttpResponse r;
    r.status = status;
    r.body = j.dump();
    return r;
}

static HttpResponse error_reply(int status, const std::string &msg)
{
    Json e = Json::object();
    e.set("error", Json::string(msg));
    return json_reply(e, status);
}

HttpResponse Orchestrator::board_post(const Json &body)
{
    if (body.type != Json::Object) return error_reply(400, "a message is an object");
    for (const char *k : {"author", "to", "topic", "text", "message_key"})
        if (const Json *v = body.get(k)) if (v->type != Json::String) return error_reply(400, std::string(k) + " must be a string");
    std::string author = trim(body.str("author")), to = trim(body.str("to", "all"));
    std::string topic = trim(body.str("topic")), text = body.str("text"), key = body.str("message_key");
    if (author.empty() || author.size() > 80 || to.empty() || to.size() > 80 || topic.size() > 160 ||
        trim(text).empty() || text.size() > 8192 || key.empty() || key.size() > 256)
        return error_reply(400, "author/to: 1..80 bytes; topic: up to 160; text: 1..8192; message_key: 1..256 (required for safe retries)");
    for (unsigned char c : author + to + topic + key)
        if (c < 32 || c == 127) return error_reply(400, "message labels cannot contain control characters");
    for (unsigned char c : text)
        if ((c < 32 && c != '\n' && c != '\r' && c != '\t') || c == 127) return error_reply(400, "text contains an unsupported control character");
    for (const char *k : {"reply_to", "job"})
        if (const Json *v = body.get(k))
            if (v->type != Json::Number || !std::isfinite(v->n) || v->n < 0 || v->n > 9007199254740991.0 || std::floor(v->n) != v->n)
                return error_reply(400, std::string(k) + " must be a nonnegative integer");
    int64_t reply = body.i64("reply_to"), job = body.i64("job");
    Json m = Json::object(), e = Json::object();
    {
        std::lock_guard<std::mutex> g(ev_mu_);
        for (const Json &old : board_) {
            if (old.str("author") != author || old.str("message_key") != key) continue;
            if (old.str("to") != to || old.str("text") != text || old.i64("reply_to") != reply ||
                old.i64("job") != job || (!topic.empty() && old.str("topic") != topic))
                return error_reply(409, "message_key already identifies a different message by this author");
            Json out = old; out.set("duplicate", Json::boolean(true));
            return json_reply(out);
        }
        int64_t thread = 0;
        if (reply) {
            auto parent = std::find_if(board_.begin(), board_.end(), [&](const Json &x) { return x.i64("id") == reply; });
            if (parent == board_.end()) return error_reply(400, "reply_to is not a retained message");
            thread = parent->i64("thread", reply);
            if (topic.empty()) topic = parent->str("topic");
        }
        if (job && jobs_.find(job) == jobs_.end()) return error_reply(400, "job is unknown");
        int64_t id = ++event_seq_;
        m.set("id", Json::number((double)id));
        m.set("time", Json::string(now_iso()));
        m.set("author", Json::string(author));
        m.set("to", Json::string(to));
        m.set("topic", Json::string(topic.empty() ? "general" : topic));
        m.set("text", Json::string(text));
        m.set("thread", Json::number((double)(thread ? thread : id)));
        m.set("reply_to", Json::number((double)reply));
        m.set("job", Json::number((double)job));
        m.set("message_key", Json::string(key));
        board_.push_back(m);
        if (board_.size() > 2000) board_.pop_front();
        e.set("seq", Json::number((double)id));
        e.set("time", *m.get("time"));
        e.set("event", Json::string("board_message"));
        // job is inside the message: a discussion must not become a job recovery record.
        e.set("message", m);
        events_.push_back(e);
        if (events_.size() > 10000) events_.pop_front();
    }
    store_.put_journal(e.dump());
    save_state();
    ev_cv_.notify_all();
    return json_reply(m, 201);
}

Json Orchestrator::board_read(const HttpRequest &req)
{
    int64_t since = std::max<int64_t>(0, std::atoll(req.param("since", "0").c_str()));
    int64_t thread = std::atoll(req.param("thread", "0").c_str()), job = std::atoll(req.param("job", "0").c_str());
    size_t limit = (size_t)std::max(1LL, std::min(500LL, std::atoll(req.param("limit", "100").c_str())));
    double wait = std::max(0.0, std::min(60.0, std::atof(req.param("wait", "0").c_str())));
    std::string to = req.param("to"), author = req.param("author"), topic = req.param("topic");
    auto matches = [&](const Json &m) {
        return m.i64("id") > since && (to.empty() || m.str("to") == to || m.str("to") == "all") &&
            (author.empty() || m.str("author") == author) && (topic.empty() || m.str("topic") == topic) &&
            (!thread || m.i64("thread") == thread) && (!job || m.i64("job") == job);
    };
    std::unique_lock<std::mutex> lk(ev_mu_);
    bool reset = since > event_seq_;
    if (reset) since = 0;
    if (!reset && wait > 0)
        ev_cv_.wait_for(lk, std::chrono::milliseconds((long long)(wait * 1000)), [&] {
            return std::any_of(board_.begin(), board_.end(), matches);
        });
    Json out = Json::object(), messages = Json::array();
    bool more = false;
    int64_t cursor = event_seq_;
    for (const Json &m : board_) {
        if (!matches(m)) continue;
        if (messages.a.size() == limit) { more = true; cursor = messages.a.back().i64("id"); break; }
        messages.push(m);
    }
    int64_t oldest = board_.empty() ? 0 : board_.front().i64("id");
    out.set("messages", messages);
    out.set("next_since", Json::number((double)cursor));
    out.set("more", Json::boolean(more));
    out.set("oldest_id", Json::number((double)oldest));
    out.set("reset", Json::boolean(reset));
    out.set("truncated", Json::boolean(board_.size() == 2000 && since < oldest));
    return out;
}

bool Orchestrator::lock_for(Lock &lk, double seconds)
{
    return lk.try_lock_for(std::chrono::milliseconds((long long)(std::max(0.0, seconds) * 1000)));
}

HttpResponse Orchestrator::busy_reply()
{
    Json h = health_json();
    std::string what = h.str("busy");
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.1f", h.num("busy_for_s"));
    Json o = Json::object();
    o.set("error", Json::string("the scheduler is busy (" + (what.empty() ? std::string("a tick") : what) + " for " + buf +
                                " s); nothing was changed -- retry (a submit with a submit_key is safe to repeat)"));
    o.set("health", h);
    HttpResponse r = json_reply(o, 503);
    r.headers = "Retry-After: 5\r\n";
    return r;
}

/* a reply from the snapshot while the scheduler is busy: marked stale in the body (objects) and a header */
static void mark_stale(HttpResponse &r, double age)
{
    char buf[64];
    std::snprintf(buf, sizeof buf, "X-Orch-Stale: %.1f\r\n", age);
    r.headers += buf;
}

HttpResponse Orchestrator::handle(const HttpRequest &req)
{
    const std::string &p = req.path;
    auto snapshot = [&]() {
        std::lock_guard<std::mutex> g(snap_mu_);
        return snap_;
    };
    if (req.method == "GET" && (p == "/" || p == "/index.html")) {
        HttpResponse r;
        r.content_type = "text/html; charset=utf-8";
        r.body = dashboard_html();
        return r;
    }
    /* a live swap (user, 2026-10-08: "we should be able to swap the orch in live without disrupting workflows"):
     * the old engine stops changing anything, flushes every queued write -- records, journal, state -- answers, and
     * exits; its jobs run on in their job objects and the new engine re-opens them. Changes meanwhile get 503, which
     * clients retry (with their submit_key) until the new engine answers. */
    if (handing_over_.load() && req.method == "POST" && p != "/api/handover") {
        Json o = Json::object();
        o.set("error", Json::string("the orchestrator is handing over to a new engine; nothing was changed -- retry in a "
                                    "few seconds (a submit with a submit_key is safe to repeat)"));
        HttpResponse r = json_reply(o, 503);
        r.headers = "Retry-After: 5\r\n";
        return r;
    }
    if (req.method == "POST" && p == "/api/handover") {
        Lock lk(mu_, std::defer_lock);
        if (!lock_for(lk, cfg_.api_write_wait_s)) return busy_reply();
        handing_over_ = true;                             /* no tick changes anything from here on */
        service_event("handover", "a new engine takes over: every queued write is flushed; the jobs run on");
        save_state();
        lk.unlock();
        double wait_s = std::max(1.0, std::atof(req.param("wait_s", "120").c_str()));
        bool flushed = flush_files(wait_s);
        Json o = Json::object();
        o.set("ok", Json::boolean(flushed));
        o.set("flushed", Json::boolean(flushed));
        o.set("pid", Json::number((double)sys_pid()));
        if (!flushed) {
            handing_over_ = false;                        /* the disk did not keep up: serve on, the caller decides */
            o.set("error", Json::string("the queued writes did not reach the disk within " + std::to_string((int)wait_s) +
                                        " s; still serving"));
            return json_reply(o, 503);
        }
        std::function<void()> done = handover_exit_ ? handover_exit_ : std::function<void()>([] { sys_exit_now(0); });
        std::thread([done] { sys_sleep(0.5); done(); }).detach();   /* after this reply has gone out */
        return json_reply(o);
    }
    if (req.method == "GET" && p == "/api/ping") {          /* never waits for the scheduler */
        Json o = Json::object();
        o.set("ok", Json::boolean(true));
        o.set("service", Json::string("vesuvius-orchestrator"));
        o.set("version", Json::number(2));
        Json capabilities = Json::array();
        capabilities.push(Json::string("after_ended"));
        capabilities.push(Json::string("gpu_fallback"));
        capabilities.push(Json::string("offload"));             /* resources.offload, interactive places (2026-11-03) */
        capabilities.push(Json::string("place"));               /* portable jobs: the place block and the runner (step 1) */
        o.set("capabilities", capabilities);
        o.set("pid", Json::number((double)sys_pid()));
        o.set("port", Json::number(cfg_.port));
        o.set("state_dir", Json::string(cfg_.state_dir));
        o.set("health", health_json());
        return json_reply(o);
    }
    if (req.method == "GET" && p == "/api/status") {
        Lock lk(mu_, std::defer_lock);
        if (lock_for(lk, cfg_.api_read_wait_s)) return json_reply(status_locked());
        auto s = snapshot();
        if (!s) return busy_reply();
        Json o = s->status;
        o.set("stale", Json::boolean(true));
        o.set("stale_s", Json::number(std::floor((now_seconds() - s->built) * 10) / 10));
        o.set("health", health_json());
        HttpResponse r = json_reply(o);
        mark_stale(r, now_seconds() - s->built);
        return r;
    }
    if (req.method == "POST" && (p == "/api/pause" || p == "/api/resume")) {
        Lock lk(mu_, std::defer_lock);
        if (!lock_for(lk, cfg_.api_write_wait_s)) return busy_reply();
        set_paused_locked(p == "/api/pause", req.param("reason"));
        Json o = Json::object();
        o.set("paused", Json::boolean(p == "/api/pause"));
        return json_reply(o);
    }
    if (req.method == "POST" && p == "/api/report") {     /* a status report from any process of a running job */
        Json body;
        if (json_parse(req.body, body)) return error_reply(400, "the body is not JSON");
        Lock lk(mu_, std::defer_lock);
        if (!lock_for(lk, cfg_.api_write_wait_s)) return busy_reply();
        std::string err;
        int64_t id = report_locked(0, (uint32_t)body.i64("pid", 0), body, err);
        if (id < 0) return error_reply(404, err);
        Json o = Json::object();
        o.set("id", Json::number((double)id));
        return json_reply(o);
    }
    if (req.method == "GET" && p == "/api/events") {        /* its own lock: a long poll never touches the scheduler */
        int64_t since = std::atoll(req.param("since", "0").c_str());
        double wait = std::min(60.0, std::atof(req.param("wait", "0").c_str()));
        return json_reply(events_since(since, wait));
    }
    if (p == "/api/board" && req.method == "GET") return json_reply(board_read(req));
    if (p == "/api/board" && req.method == "POST") {
        Json body;
        if (json_parse(req.body, body)) return error_reply(400, "the body is not JSON");
        Lock lk(mu_, std::defer_lock);
        if (!lock_for(lk, cfg_.api_write_wait_s)) return busy_reply();
        if (handing_over_.load()) return error_reply(503, "the orchestrator is handing over; retry with the same message_key");
        return board_post(body);
    }
    /* offloading to a machine on or off (2026-11-03): POST /api/machines/NAME/offload {"enabled": bool, "reason": text}; on
     * also ends a down mark. The status's machines[].offload shows it. */
    if (p.compare(0, 14, "/api/machines/") == 0 && req.method == "POST") {
        std::string rest = p.substr(14);
        size_t slash = rest.find('/');
        if (slash == std::string::npos || rest.substr(slash + 1) != "offload") return error_reply(404, "unknown machine route (POST /api/machines/NAME/offload)");
        Json body;
        if (json_parse(req.body, body) || body.type != Json::Object || !body.get("enabled") || body.get("enabled")->type != Json::Bool)
            return error_reply(400, "provide {\"enabled\": true|false, \"reason\": text}");
        if (handing_over_.load()) return error_reply(503, "the orchestrator is handing over; retry after it restarts");
        std::string err, machine = rest.substr(0, slash);
        int st = set_offload(machine, body.flag("enabled"), body.str("reason"), err);
        if (st) return st == 503 ? busy_reply() : error_reply(st, err);
        Lock lk(mu_, std::defer_lock);
        if (!lock_for(lk, cfg_.api_read_wait_s)) { Json o = Json::object(); o.set("ok", Json::boolean(true)); return json_reply(o); }
        Json o = offload_json(machine);
        o.set("machine", Json::string(machine));
        return json_reply(o);
    }
    if (p == "/api/memory/predict" && req.method == "POST") {
        Json spec;
        if (json_parse(req.body, spec)) return error_reply(400, "the body is not JSON");
        Job j;
        if (const char *e = job_from_spec(spec, j)) return error_reply(400, e);
        Lock lk(mu_, std::defer_lock);
        if (!lock_for(lk, cfg_.api_read_wait_s)) return busy_reply();
        return json_reply(predict_memory(j));
    }
    if (p == "/api/jobs" && req.method == "POST") {
        Json spec;
        if (const char *e = json_parse(req.body, spec)) return error_reply(400, std::string("bad JSON: ") + e);
        Lock lk(mu_, std::defer_lock);
        /* a change that cannot get the lock in time is refused, never done late: the client has not given up yet, so
         * its retry cannot meet a request that is still waiting here */
        if (!lock_for(lk, cfg_.api_write_wait_s)) return busy_reply();
        std::string err;
        bool dup = false;
        int64_t id = submit_locked(spec, err, &dup);
        if (id < 0) return error_reply(400, err);
        Json o = Json::object();
        o.set("id", Json::number((double)id));
        if (dup) {
            o.set("duplicate", Json::boolean(true));
            auto it = jobs_.find(id);
            if (it != jobs_.end()) o.set("state", Json::string(it->second.state));
        }
        return json_reply(o, dup ? 200 : 201);
    }
    if (p == "/api/jobs" && req.method == "GET") {
        std::string state = req.param("state"), owner = req.param("owner"), tag = req.param("tag");
        size_t limit = (size_t)std::max(1LL, std::atoll(req.param("limit", "200").c_str()));
        auto keep = [&](const std::string &st, const std::string &ow, const Json *tags) {
            if (!state.empty() && st != state) return false;
            if (!owner.empty() && ow != owner) return false;
            if (tag.empty()) return true;
            if (!tags) return false;
            for (const Json &t : tags->a) if (t.s == tag) return true;
            return false;
        };
        Json list = Json::array();
        Lock lk(mu_, std::defer_lock);
        if (lock_for(lk, cfg_.api_read_wait_s)) {
            for (auto it = jobs_.rbegin(); it != jobs_.rend() && list.a.size() < limit; ++it) {
                const Job &j = it->second;
                if (!state.empty() && j.state != state) continue;
                if (!owner.empty() && j.owner != owner) continue;
                if (!tag.empty() && std::find(j.tags.begin(), j.tags.end(), tag) == j.tags.end()) continue;
                list.push(list_entry(j));
            }
            return json_reply(list);
        }
        auto s = snapshot();
        if (!s) return busy_reply();
        for (const Json &e : s->list) {
            if (list.a.size() >= limit) break;
            if (keep(e.str("state"), e.str("owner"), e.get("tags"))) list.push(e);
        }
        HttpResponse r = json_reply(list);
        mark_stale(r, now_seconds() - s->built);
        return r;
    }
    if (p.compare(0, 10, "/api/jobs/") == 0) {
        std::string rest = p.substr(10);
        size_t slash = rest.find('/');
        int64_t id = std::atoll(rest.substr(0, slash).c_str());
        std::string verb = slash == std::string::npos ? "" : rest.substr(slash + 1);
        if (verb.empty() && req.method == "GET") {
            Lock lk(mu_, std::defer_lock);
            if (lock_for(lk, cfg_.api_read_wait_s)) {
                auto it = jobs_.find(id);
                return it == jobs_.end() ? error_reply(404, "no such job") : json_reply(job_json_locked(it->second));
            }
            auto s = snapshot();
            if (!s) return busy_reply();
            auto f = s->full.find(id);
            if (f == s->full.end()) return busy_reply();     /* newer than the snapshot, perhaps: not a 404 */
            Json o = f->second;
            o.set("stale", Json::boolean(true));
            o.set("stale_s", Json::number(std::floor((now_seconds() - s->built) * 10) / 10));
            HttpResponse r = json_reply(o);
            mark_stale(r, now_seconds() - s->built);
            return r;
        }
        if (verb == "log" && req.method == "GET") {
            std::string path;
            {
                Lock lk(mu_, std::defer_lock);
                if (lock_for(lk, cfg_.api_read_wait_s)) {
                    auto it = jobs_.find(id);
                    if (it == jobs_.end()) return error_reply(404, "no such job");
                    path = it->second.log_path;
                } else {
                    auto s = snapshot();
                    auto f = s ? s->full.find(id) : std::map<int64_t, Json>::const_iterator();
                    if (!s || f == s->full.end()) return busy_reply();
                    path = f->second.str("log_path");
                }
            }
            uint64_t bytes = (uint64_t)std::max(1LL, std::atoll(req.param("bytes", "65536").c_str()));
            uint64_t size = file_size(path);
            HttpResponse r;
            r.content_type = "text/plain; charset=utf-8";
            FILE *f = path.empty() ? nullptr : sys_fopen(path, "rb");
            if (f) {
                uint64_t from = size > bytes ? size - bytes : 0;
                sys_fseek64(f, (int64_t)from, SEEK_SET);
                r.body.resize((size_t)(size - from));
                r.body.resize(fread(&r.body[0], 1, r.body.size(), f));
                fclose(f);
            }
            return r;
        }
        if (verb == "tree" && req.method == "GET") {          /* what kill would terminate (the dashboard's confirm) */
            uint32_t pid = 0;
            uint64_t created = 0;
            {
                Lock lk(mu_, std::defer_lock);
                if (!lock_for(lk, cfg_.api_read_wait_s)) return busy_reply();
                auto it = jobs_.find(id);
                if (it == jobs_.end()) return error_reply(404, "no such job");
                if (state_active(it->second.state)) { pid = it->second.external_pid; created = it->second.external_created; }
            }
            Json o = Json::object(), a = Json::array();
            if (pid)
                for (const auto &pn : proc_tree_names(pid, created)) {
                    Json x = Json::object();
                    x.set("pid", Json::number(pn.first));
                    x.set("name", Json::string(pn.second));
                    a.push(x);
                }
            o.set("adopted", Json::boolean(pid != 0));
            o.set("processes", a);
            return json_reply(o);
        }
        if (req.method != "POST") return error_reply(405, "unknown job verb");
        Json body = Json::object();
        if ((verb == "report" || verb == "requeue" || verb == "memory" || verb == "resources" || verb == "claim") &&
            !req.body.empty() && json_parse(req.body, body))
            return error_reply(400, "the body is not JSON");
        Lock lk(mu_, std::defer_lock);
        if (!lock_for(lk, cfg_.api_write_wait_s)) return busy_reply();
        if (handing_over_.load()) return error_reply(503, "the orchestrator is handing over; retry after it restarts");
        auto it = jobs_.find(id);
        if (it == jobs_.end()) return error_reply(404, "no such job");
        std::string err;
        if (verb == "claim") {
            Json out;
            int status = set_claim_locked(it->second, body, out, err);
            return status == 200 ? json_reply(out) : error_reply(status, err);
        }
        if (verb == "memory" || verb == "resources") {
            Job &j = it->second;
            bool all_resources = verb == "resources";
            if (j.state != "queued" && j.state != "held")
                return error_reply(409, "only a queued or held job's resources can change (POST /api/jobs/ID/claim changes a running job's memory claim)");
            if (body.type != Json::Object || body.o.empty()) return error_reply(400, "provide resource fields as a non-empty object");
            Json spec = job_to_json(j);
            Json *resources = spec.get("resources");
            /* An automatic job's effective claim is not its cold-start fallback. Keep the requested value even
             * when the patch changes only its GPU or thread count, which may select a different history key. */
            resources->set("mem_gb", Json::number(j.mem_requested_gb));
            for (const auto &kv : body.o) {
                bool memory_field = kv.first == "mem_gb" || kv.first == "mem_mode" || kv.first == "mem_key" ||
                                    kv.first == "mem_tolerance" || kv.first == "mem_min_gb" || kv.first == "mem_max_gb";
                if (!memory_field) {
                    if (!all_resources) return error_reply(400, "only memory resource fields can change here");
                    const Json &v = kv.second;
                    if (kv.first == "threads") {
                        if (v.type != Json::Number || !std::isfinite(v.n) || v.n < 1 || v.n > 4096 || std::floor(v.n) != v.n)
                            return error_reply(400, "threads must be an integer in [1, 4096]");
                    } else if (kv.first == "gpu") {
                        if (v.type != Json::String || v.s.empty()) return error_reply(400, "gpu must be a non-empty string");
                        bool known = v.s == "none" || v.s == "any";
                        for (const Gpu &g : cfg_.gpus) if (g.name == v.s) known = true;
                        if (!known) return error_reply(400, "unknown gpu '" + v.s + "'");
                    } else if (kv.first == "gpu_lock" || kv.first == "gpu_fallback" || kv.first == "offload") {
                        /* offload: only for a job whose code reads ORCH_MACHINE (scripts\orchestrator\offload.py) -- any other
                         * job offloaded would run here without a card */
                        if (v.type != Json::Bool) return error_reply(400, kv.first + " must be a boolean");
                    } else if (kv.first == "offload_mem_gb") {
                        if (v.type != Json::Number) return error_reply(400, "offload_mem_gb must be a number");
                    } else if (kv.first == "gpu_wait_s") {
                        if (v.type != Json::Number || !std::isfinite(v.n) || v.n < 0)
                            return error_reply(400, "gpu_wait_s must be finite and nonnegative");
                    } else if (kv.first == "slots") {
                        if (v.type != Json::Array) return error_reply(400, "slots must be an array of distinct non-empty strings");
                        std::set<std::string> seen;
                        for (const Json &slot : v.a)
                            if (slot.type != Json::String || slot.s.empty() || !seen.insert(slot.s).second)
                                return error_reply(400, "slots must be an array of distinct non-empty strings");
                    } else return error_reply(400, "unknown resource field '" + kv.first + "'");
                }
                resources->set(kv.first, kv.second);
            }
            Job parsed;
            if (const char *e = job_from_spec(spec, parsed)) return error_reply(400, e);
            /* Nothing above mutates the job: a malformed field must not partially apply an edit. The scheduler
             * lock also prevents admission from racing this update. IDs, dependencies and attempts stay intact. */
            j.memory = parsed.memory;
            j.cpu_key = job_cpu_key(j);                   /* the CPU autopilot asks for the edited workload's cores */
            j.mem_requested_gb = parsed.mem_requested_gb;
            j.mem_gb = parsed.mem_gb;
            j.threads = parsed.threads;
            j.gpu = parsed.gpu;
            j.gpu_fallback = parsed.gpu_fallback;
            j.gpu_wait_s = parsed.gpu_wait_s;
            j.gpu_lock = parsed.gpu_lock;
            j.slots = parsed.slots;
            j.offload = parsed.offload;
            j.offload_mem_gb = parsed.offload_mem_gb;
            j.memory_history_key = memory_identity(j);
            for (auto r = gpu_reserved_.begin(); r != gpu_reserved_.end();)
                if (r->second == j.id) r = gpu_reserved_.erase(r); else ++r;
            j.reason = j.state == "held" ? "held" : "waiting for admission after resource update";
            refresh_memory(true);
            persist(j);
            event(j, all_resources ? "resources_changed" : "memory_policy");
            Json out = job_json_locked(j);
            out.set("gpu_lock_effective", Json::boolean(job_locks_gpu(j, cfg_)));
            return json_reply(out);
        }
        if (verb == "cancel" || verb == "stop") {
            bool ok = verb == "cancel" ? cancel_locked(id, err) : stop_locked(id, err);
            if (!ok) return error_reply(409, err);
            return json_reply(job_json_locked(it->second));
        }
        if (verb == "kill") {
            int n = 0;
            if (!kill_locked(id, err, &n)) return error_reply(409, err);
            Json o = job_json_locked(it->second);
            o.set("killed_processes", Json::number(n));
            return json_reply(o);
        }
        if (verb == "requeue") {
            if (!requeue_locked(id, body, err)) return error_reply(409, err);
            return json_reply(job_json_locked(it->second));
        }
        if (verb == "report") {
            if (report_locked(id, 0, body, err) < 0) return error_reply(409, err);
            return json_reply(job_json_locked(it->second));
        }
        if (verb == "hold" || verb == "release" || verb == "priority") {
            Job &j = it->second;
            if (verb == "hold") { if (j.state != "queued") return error_reply(409, "only a queued job can be held"); j.state = "held"; }
            else if (verb == "release") { if (j.state != "held") return error_reply(409, "the job is not held"); j.state = "queued"; }
            else {
                if (j.state != "queued" && j.state != "held") return error_reply(409, "only a waiting job's priority can change");
                j.priority = (int)std::atoll(req.param("value", "0").c_str());
            }
            persist(j);
            event(j, verb);
            return json_reply(job_to_json(j));
        }
        return error_reply(405, "unknown job verb");
    }
    return error_reply(404, "unknown route");
}

/* ---- selftest -------------------------------------------------------------------- */

static int admission_selftest()
{
    int fails = 0;
    Config cfg;
    cfg.memory_reserve_gb = 10;
    cfg.cpu_fraction = 0.75;
    cfg.slots["bottom_up"] = 1;
    cfg.gpus = {{"pro6000", 0, 96, ""}, {"pro4000", 1, 24, ""}};
    Machine m;
    m.commit_free_gb = 110;
    m.commit_total_gb = 400;
    m.cores = 8;                                   /* cap 6 threads */
    auto mk = [](int64_t id, double mem, int threads, int prio = 0) {
        Job j; j.id = id; j.mem_gb = mem; j.threads = threads; j.priority = prio; return j;
    };
    auto launched = [](const std::vector<Decision> &d) {
        std::vector<int64_t> v;
        for (const auto &x : d) if (x.launch) v.push_back(x.id);
        return v;
    };
    {   /* One preparation job: free GPU, known short wait, long/unknown wait, no cards. */
        Job prep=mk(1,4,2);prep.gpu="any";prep.gpu_fallback=true;prep.gpu_wait_s=120;
        auto dec=plan_admission({&prep},Usage(),m,cfg);
        fails+=!dec[0].launch || dec[0].gpu.empty();
        Usage u;u.gpus_busy["pro6000"]=u.gpus_busy["pro4000"]=true;
        u.gpu_jobs["pro6000"]={9};u.gpu_jobs["pro4000"]={10};
        dec=plan_admission({&prep},u,m,cfg);
        fails+=!dec[0].launch || !dec[0].gpu.empty();
        u.gpu_available_in_s["pro6000"]=30;
        dec=plan_admission({&prep},u,m,cfg);fails+=dec[0].launch;
        Job ahead=mk(2,4,2,10);ahead.gpu="any";
        dec=plan_admission({&ahead,&prep},u,m,cfg);fails+=!dec[1].launch || !dec[1].gpu.empty();
        u.gpu_available_in_s["pro6000"]=600;
        dec=plan_admission({&prep},u,m,cfg);fails+=!dec[0].launch || !dec[0].gpu.empty();
        u.gpu_available_in_s["pro6000"]=10;prep.submitted="2000-01-01T00:00:00Z";
        dec=plan_admission({&prep},u,m,cfg);fails+=!dec[0].launch || !dec[0].gpu.empty();
        /* 2026-11-04: a chained job (submitted long ago, runnable only 5 s ago: its dependency just ended) waits for a
         * card freeing within its budget instead of falling back; runnable for longer than the budget, or with less
         * of it left than the card's wait, it falls back. A job never seen runnable keeps its submission (above). */
        const double t_ready=(double)time(nullptr);
        prep.ready_since=t_ready-5;
        dec=plan_admission({&prep},u,m,cfg);
        fails+=dec[0].launch || dec[0].reason.find("expected soon")==std::string::npos;
        prep.ready_since=t_ready-200;
        dec=plan_admission({&prep},u,m,cfg);fails+=!dec[0].launch || !dec[0].gpu.empty();
        prep.ready_since=t_ready-115;                     /* 5 s of the budget left, the card in 10 s */
        dec=plan_admission({&prep},u,m,cfg);fails+=!dec[0].launch || !dec[0].gpu.empty();
        prep.ready_since=0;
        /* note_ready: set by the first pass that admits, kept by later ones, cleared while admissions are closed */
        Job rj=mk(5,1,1);
        note_ready(rj,false,100);fails+=rj.ready_since!=0;
        note_ready(rj,true,200);fails+=rj.ready_since!=200;
        note_ready(rj,true,300);fails+=rj.ready_since!=200;
        note_ready(rj,false,400);fails+=rj.ready_since!=0;
        note_ready(rj,true,500);fails+=rj.ready_since!=500;
        Config no_cards=cfg;no_cards.gpus.clear();
        dec=plan_admission({&prep},Usage(),m,no_cards);fails+=!dec[0].launch || !dec[0].gpu.empty();
        prep.argv={"test-preparation"};
        Job back;Json js=job_to_json(prep);
        fails+=job_from_spec(js,back)!=nullptr || !back.gpu_fallback || back.gpu_wait_s!=120;
    }
    {   /* priority order, and a job that does not fit reserves its memory */
        Job a = mk(1, 50, 1), b = mk(2, 80, 1, 5), c = mk(3, 30, 1), d = mk(4, 10, 1);
        auto dec = plan_admission({&a, &b, &c, &d}, Usage(), m, cfg);
        /* 100 GB available: b (80, prio 5) first, then a (50) cannot fit and reserves, c (30) cannot fit, d (10) cannot: 100-80-50 < 0 */
        fails += launched(dec) != std::vector<int64_t>{2};
        m.commit_free_gb = 200;                    /* 190 available: b 80, a 50, c 30, d 10 all fit */
        dec = plan_admission({&a, &b, &c, &d}, Usage(), m, cfg);
        fails += launched(dec).size() != 4;
        m.commit_free_gb = 110;
    }
    {   /* a slot admits one; a job without the slot still runs */
        Job a = mk(1, 5, 1), b = mk(2, 5, 1), c = mk(3, 5, 1);
        a.slots = {"bottom_up"}; b.slots = {"bottom_up"};
        auto dec = plan_admission({&a, &b, &c}, Usage(), m, cfg);
        fails += launched(dec) != std::vector<int64_t>({1, 3});
        Usage u; u.slots["bottom_up"] = 1;
        dec = plan_admission({&b}, u, m, cfg);
        fails += !launched(dec).empty() || dec[0].reason != "waiting for slot bottom_up";
    }
    {   /* threads: 6 of 8 cores; a big job reserves threads */
        Job a = mk(1, 1, 4), b = mk(2, 1, 4), c = mk(3, 1, 2), d = mk(4, 1, 2);
        auto dec = plan_admission({&a, &b, &c, &d}, Usage(), m, cfg);
        /* a 4 (2 left), b 4 waits and reserves (-2), c 2 waits, d 2 waits */
        fails += launched(dec) != std::vector<int64_t>{1};
        Job huge = mk(5, 1, 64);                   /* more threads than the cap: clamped, runs alone */
        dec = plan_admission({&huge}, Usage(), m, cfg);
        fails += launched(dec) != std::vector<int64_t>{5};
    }
    {   /* GPUs: by name, or any free one */
        Job a = mk(1, 1, 1), b = mk(2, 1, 1), c = mk(3, 1, 1);
        a.gpu = "pro6000"; b.gpu = "pro6000"; c.gpu = "any";
        auto dec = plan_admission({&a, &b, &c}, Usage(), m, cfg);
        fails += launched(dec) != std::vector<int64_t>({1, 3}) || dec[2].gpu != "pro4000";
    }
    {   /* a claim larger than the machine never reserves */
        Job a = mk(1, 1000, 1), b = mk(2, 20, 1);
        auto dec = plan_admission({&a, &b}, Usage(), m, cfg);
        fails += launched(dec) != std::vector<int64_t>{2};
    }
    {   /* running jobs' uncommitted claims count against the free commit */
        Usage u; u.claimed_uncommitted_gb = 90;
        Job a = mk(1, 20, 1);
        auto dec = plan_admission({&a}, u, m, cfg);   /* 110 - 10 - 90 = 10 < 20 */
        fails += !launched(dec).empty();
    }
    {   /* a job on another machine (2026-10-12): its slot is its limit, not this box's memory or threads */
        int f0 = fails;
        Config rc = cfg;
        rc.slots["worker_gpu"] = 1;
        auto remote = [&](int64_t id, int prio = 0) { Job j = mk(id, 0.25, 1, prio); j.machine = "worker"; j.slots = {"worker_gpu"}; return j; };
        /* 100 GB available: big (150 GB, priority 5) cannot fit and reserves it all, so a 0.5 GB local job waits behind
         * it; the first worker job starts anyway and the second waits for the machine's slot */
        Job big = mk(1, 150, 1, 5), small = mk(2, 0.5, 1), r1 = remote(3), r2 = remote(4);
        auto dec = plan_admission({&big, &small, &r1, &r2}, Usage(), m, rc);
        fails += launched(dec) != std::vector<int64_t>{3};
        fails += dec[1].reason.compare(0, 18, "waiting for memory") != 0 || dec[3].reason != "waiting for slot worker_gpu (machine worker)";
        /* every thread in use: a local job waits for CPU, a worker job starts */
        Usage busy; busy.threads = 6;
        Job l = mk(5, 1, 1), r3 = remote(6);
        dec = plan_admission({&l, &r3}, busy, m, rc);
        fails += launched(dec) != std::vector<int64_t>{6} || dec[0].reason.compare(0, 15, "waiting for CPU") != 0;
        /* ... and takes none: a 6-thread local job behind a 4-thread worker job still fits the 6 */
        Job r4 = remote(7, 9), wide = mk(8, 1, 6);
        r4.threads = 4;
        dec = plan_admission({&wide, &r4}, Usage(), m, rc);
        fails += launched(dec) != std::vector<int64_t>({7, 8});
        /* its controller's claim is taken: a local job behind it in the same pass sees 100 - 0.25 */
        Job r5 = remote(9, 9), fill = mk(10, 99.9, 1);
        dec = plan_admission({&fill, &r5}, Usage(), m, rc);
        fails += launched(dec) != std::vector<int64_t>{9};
        /* its slot in use: it waits and reserves nothing, so a local job that needs all 100 GB starts */
        Usage held; held.slots["worker_gpu"] = 1;
        Job r6 = remote(11), all = mk(12, 100, 1);
        dec = plan_admission({&r6, &all}, held, m, rc);
        fails += launched(dec) != std::vector<int64_t>{12} || dec[0].reason != "waiting for slot worker_gpu (machine worker)";
        if (fails != f0) std::fprintf(stderr, "  orch admission (machine): %d check(s) failed\n", fails - f0);
    }
    {   /* slot shares (2026-10-14): the extension 2, the research line 1, the 64^3 lane 1 (by tag) of 4 worker_gpu slots */
        int f0 = fails;
        Config sc = cfg;
        sc.slots["worker_gpu"] = 4;
        Config::SlotShare ext, ink, c64;
        ext.owner_prefix = "region_job:pherc0211_ext_"; ext.share = 2;
        ink.owner_prefix = "worker-ink-model"; ink.share = 1;
        c64.tag = "pherc0211_c64"; c64.share = 1;
        sc.slot_shares["worker_gpu"] = {ext, ink, c64};
        auto rj = [&](int64_t id, const char *owner, int prio) {
            Job j = mk(id, 0.25, 1, prio); j.machine = "worker"; j.slots = {"worker_gpu"}; j.owner = owner; return j;
        };
        /* two extension bands and one unshared job run (3 of 4); a research job waits: the free slot goes to it, not
         * to a third extension band of higher priority */
        Usage u; u.slots["worker_gpu"] = 3; u.share_running["worker_gpu"] = {2, 0, 0};
        Job e1 = rj(1, "region_job:pherc0211_ext_t1", 9), r1 = rj(2, "worker-ink-model", 6);
        auto dec = plan_admission({&e1, &r1}, u, m, sc);
        fails += launched(dec) != std::vector<int64_t>{2} ||
                 dec[0].reason != "waiting for slot worker_gpu (machine worker): its share (2) is in use while another share waits";
        /* no other share waits: the extension takes it (work-conserving), ahead of an unshared -5 job */
        Job sw = rj(3, "region_job:pherc0846b_c21_z09728", -5);
        dec = plan_admission({&e1, &sw}, u, m, sc);
        fails += launched(dec) != std::vector<int64_t>{1};
        /* a share AT its share does not hold anyone back: research runs its one, another research job waits */
        Usage u2; u2.slots["worker_gpu"] = 3; u2.share_running["worker_gpu"] = {2, 1, 0};
        Job r2 = rj(4, "worker-ink-model", 6);
        dec = plan_admission({&e1, &r2}, u2, m, sc);
        fails += launched(dec) != std::vector<int64_t>{1};
        /* one pass, 3 free: an extension band under its share starts (2 now), the next waits for the 64^3 lane, which
         * counts by its tag and starts */
        Usage u3; u3.slots["worker_gpu"] = 1; u3.share_running["worker_gpu"] = {1, 0, 0};
        Job e2 = rj(5, "region_job:pherc0211_ext_b1", 9), e3 = rj(6, "region_job:pherc0211_ext_t2", 8), c1 = rj(7, "vesuvius-c-72", 7);
        c1.tags = {"pherc0211_c64"};
        dec = plan_admission({&e2, &e3, &c1}, u3, m, sc);
        fails += launched(dec) != std::vector<int64_t>({5, 7});
        /* the next pass (the lane running): nothing waits under its share, so the extension's band takes the last slot */
        Usage u4; u4.slots["worker_gpu"] = 3; u4.share_running["worker_gpu"] = {2, 0, 1};
        dec = plan_admission({&e3}, u4, m, sc);
        fails += launched(dec) != std::vector<int64_t>{6};
        /* the slot full: plain "waiting for slot" whatever the shares */
        Usage u5; u5.slots["worker_gpu"] = 4; u5.share_running["worker_gpu"] = {1, 1, 1};
        dec = plan_admission({&e3}, u5, m, sc);
        fails += !launched(dec).empty() || dec[0].reason != "waiting for slot worker_gpu (machine worker)";
        fails += slot_share_of(sc, "worker_gpu", c1) != 2 || slot_share_of(sc, "worker_gpu", e2) != 0 ||
                 slot_share_of(sc, "worker_gpu", sw) != -1 || slot_share_of(sc, "bottom_up", e2) != -1;
        /* no shares configured: exactly the old admission */
        dec = plan_admission({&e1, &r1}, u, m, cfg);
        fails += !launched(dec).empty();                     /* cfg has no worker_gpu slot: capacity 1, 3 in use */
        if (fails != f0) std::fprintf(stderr, "  orch admission (slot shares): %d check(s) failed\n", fails - f0);
    }
    {   /* a GPU lock (2026-10-08, user: "if the ink explainer is running, it should *lock* the RTX Pro 4000 SF") */
        int f0 = fails;
        Config lc = cfg;
        lc.gpu_lock_owners = {"inkaudit"};
        Job x = mk(1, 5, 1, 9), e = mk(2, 5, 1);          /* x: priority 9; e: the explainer, a lock job by its owner */
        x.gpu = "pro4000"; e.gpu = "pro4000"; e.owner = "inkaudit";
        auto dec = plan_admission({&x, &e}, Usage(), m, lc);
        fails += launched(dec) != std::vector<int64_t>{1};                 /* numeric priority precedes a GPU lock */
        e.priority = x.priority;
        dec = plan_admission({&x, &e}, Usage(), m, lc);
        fails += launched(dec) != std::vector<int64_t>{2};                 /* a lock still wins an equal-priority tie */
        fails += !job_locks_gpu(e, lc) || job_locks_gpu(e, cfg) || job_locks_gpu(x, lc);
        Job cpu_only = mk(3, 1, 1);
        cpu_only.owner = "inkaudit";                                         /* no card: nothing to lock */
        fails += job_locks_gpu(cpu_only, lc);
        /* a card a running lock job holds is busy, and the reason says who holds it; 'any' takes the other card */
        Usage u;
        u.gpus_busy["pro4000"] = true;
        u.gpus_locked["pro4000"] = 7;
        Job y = mk(4, 1, 1), z = mk(5, 1, 1);
        y.gpu = "pro4000"; z.gpu = "any";
        dec = plan_admission({&y, &z}, u, m, lc);
        fails += launched(dec) != std::vector<int64_t>{5} || dec[1].gpu != "pro6000" ||
                 dec[0].reason != "waiting for gpu pro4000 (locked by job 7)";
        /* a waiting lock job keeps its card: a busy card it names */
        Usage ub;
        ub.gpus_busy["pro4000"] = true;
        Job w = mk(6, 1, 1);
        w.gpu = "pro4000"; w.gpu_lock = true;
        dec = plan_admission({&w}, ub, m, lc);
        fails += dec[0].launch || dec[0].reserves != "pro4000";
        /* ... and the free card it found while it waits for memory: a job behind it may not take that card */
        Job big = mk(8, 200, 1, 50), other = mk(9, 1, 1, 50);              /* 200 GB > the 100 available, equal priority */
        big.gpu = "pro4000"; big.gpu_lock = true; other.gpu = "pro4000";
        dec = plan_admission({&other, &big}, Usage(), m, lc);
        fails += dec[0].id != 8 || dec[0].launch || dec[0].reserves != "pro4000" ||
                 dec[0].reason.find("pro4000 is kept for it") == std::string::npos;
        fails += dec[1].launch || dec[1].reason.find("kept for job 8") == std::string::npos;
        /* an 'any' lock job with every card busy keeps none */
        Usage uall;
        uall.gpus_busy["pro4000"] = true;
        uall.gpus_busy["pro6000"] = true;
        Job anyl = mk(10, 1, 1);
        anyl.gpu = "any"; anyl.gpu_lock = true;
        dec = plan_admission({&anyl}, uall, m, lc);
        fails += dec[0].launch || !dec[0].reserves.empty();
        if (fails != f0) std::fprintf(stderr, "  orch admission (gpu lock): %d check(s) failed\n", fails - f0);
    }
    {   /* a background F0 lock must not reserve the resources needed by a human job's CPU prerequisite */
        Job f0 = mk(1, 200, 6, -5), human = mk(2, 8, 4, 10);
        f0.gpu = "pro6000"; f0.gpu_lock = true;
        auto dec = plan_admission({&f0, &human}, Usage(), m, cfg);
        fails += launched(dec) != std::vector<int64_t>{2} || dec[0].id != 2;
        /* Resource pressure alone also cannot put a lower-priority lock ahead of the CPU job. */
        f0.mem_gb = 1;
        dec = plan_admission({&f0, &human}, Usage(), m, cfg);
        fails += launched(dec) != std::vector<int64_t>{2} || dec[1].reason.find("waiting for CPU") == std::string::npos;
        human.gpu = "pro6000";
        dec = plan_admission({&f0, &human}, Usage(), m, cfg);
        fails += launched(dec) != std::vector<int64_t>{2} || dec[0].gpu != "pro6000";
    }
    {   /* who is on a card (2026-10-16): a GPU job waiting for a busy card says which job holds it */
        int f0 = fails;
        Usage u;
        u.gpus_busy["pro6000"] = true; u.gpu_jobs["pro6000"] = {9646};
        u.gpus_busy["pro4000"] = true; u.gpu_jobs["pro4000"] = {8285};
        Job a = mk(1, 1, 1), b = mk(2, 1, 1);
        a.gpu = "pro6000"; b.gpu = "any";
        auto dec = plan_admission({&a, &b}, u, m, cfg);
        fails += dec[0].reason != "waiting for gpu pro6000 (in use by job 9646)" ||
                 dec[1].reason != "waiting for gpu any (pro6000: job 9646; pro4000: job 8285)";
        /* ... and a card a job took earlier in the same pass is named too */
        Job c = mk(3, 1, 1, 5), d = mk(4, 1, 1);
        c.gpu = "pro6000"; d.gpu = "pro6000";
        dec = plan_admission({&c, &d}, Usage(), m, cfg);
        fails += launched(dec) != std::vector<int64_t>{3} || dec[1].reason != "waiting for gpu pro6000 (in use by job 3)";
        if (fails != f0) std::fprintf(stderr, "  orch admission (who is on a card): %d check(s) failed\n", fails - f0);
    }
    {   /* an idle card first (2026-10-16; the PRO 6000 idle 23:59-00:57 UTC with four jobs queued for it, the first of
         * them one thread short while every freed thread went to CPU-only jobs of higher priority) */
        int f0 = fails;
        Config gc = cfg;                                    /* cap 6 threads (8 cores x 0.75), 110 - 10 = 100 GB */
        gc.gpu_first_max_gb = 32;
        gc.gpu_first_max_threads = 4;
        Usage u; u.threads = 5;                             /* one thread free */
        Job cpu = mk(1, 1, 1, 9), f = mk(2, 10, 1, 5);
        f.gpu = "pro6000";
        /* off: the CPU-only job of priority 9 takes the thread, the card's job waits for CPU */
        auto dec = plan_admission({&cpu, &f}, u, m, cfg);
        fails += launched(dec) != std::vector<int64_t>{1} || !dec[1].first_for.empty();
        /* on: the idle card's next job goes first and starts on the card; the CPU-only job waits */
        dec = plan_admission({&cpu, &f}, u, m, gc);
        fails += launched(dec) != std::vector<int64_t>{2} || dec[0].id != 2 || dec[0].first_for != "pro6000" || dec[0].gpu != "pro6000" ||
                 dec[1].reason.compare(0, 15, "waiting for CPU") != 0;
        /* it does not fit yet (2 threads, 1 free): it keeps what it needs, says so, and the job it passed names it */
        Job f2 = mk(3, 10, 2, 5);
        f2.gpu = "pro6000";
        dec = plan_admission({&cpu, &f2}, u, m, gc);
        fails += !launched(dec).empty() || dec[0].id != 3 ||
                 dec[0].reason.find("next on the idle pro6000 (it goes first for the threads and memory that free)") == std::string::npos ||
                 dec[1].reason != "waiting for CPU: needs 1 threads; 1 are free but kept for 1 job ahead (job 3, next on the idle pro6000: 2 threads)";
        /* one next job per card: the second job for the same card stays in priority order behind the CPU-only job */
        Job f3 = mk(4, 10, 1, 4);
        f3.gpu = "pro6000";
        dec = plan_admission({&cpu, &f2, &f3}, u, m, gc);
        fails += dec[0].id != 3 || dec[1].id != 1 || dec[2].id != 4 || !dec[2].first_for.empty() ||
                 dec[2].reason.compare(0, 15, "waiting for CPU") != 0;
        /* a next job over the bounds moves nothing, and no job behind it is moved onto its card */
        Job big = mk(5, 64, 1, 5), small = mk(6, 1, 1, 4);
        big.gpu = "pro6000"; small.gpu = "pro6000";
        dec = plan_admission({&cpu, &big, &small}, u, m, gc);
        fails += launched(dec) != std::vector<int64_t>{1} || dec[0].id != 1 || !dec[1].first_for.empty() || !dec[2].first_for.empty();
        Job wide = mk(7, 1, 5, 5);                          /* 5 threads > 4: over the bounds too */
        wide.gpu = "pro6000";
        dec = plan_admission({&cpu, &wide}, u, m, gc);
        fails += launched(dec) != std::vector<int64_t>{1} || !dec[1].first_for.empty();
        /* the CPU autopilot's request counts against the bound, not the claim */
        wide.cpu_request = 2;
        dec = plan_admission({&cpu, &wide}, Usage(), m, gc);
        fails += dec[0].id != 7 || dec[0].first_for != "pro6000";
        /* a busy card has no next job; 'any' goes first for the idle one; one next job per idle card */
        Usage ub; ub.threads = 5; ub.gpus_busy["pro6000"] = true; ub.gpu_jobs["pro6000"] = {9};
        Job any = mk(8, 1, 1, 3), six = mk(10, 1, 1, 6);
        any.gpu = "any"; six.gpu = "pro6000";
        dec = plan_admission({&cpu, &six, &any}, ub, m, gc);
        fails += launched(dec) != std::vector<int64_t>{8} || dec[0].id != 8 || dec[0].gpu != "pro4000" || dec[0].first_for != "pro4000" ||
                 !dec[2].first_for.empty() || dec[2].reason != "waiting for gpu pro6000 (in use by job 9)";
        Job four = mk(11, 1, 1, 2);
        four.gpu = "pro4000";
        dec = plan_admission({&cpu, &f, &four}, Usage(), m, gc);    /* both idle, 6 free: each card's job first, then the CPU job */
        fails += launched(dec) != std::vector<int64_t>({2, 11, 1}) || dec[0].id != 2 || dec[1].id != 11;
        /* a card a waiting lock job wants is not anyone's next: it stays kept for the lock job */
        Config lgc = gc;
        lgc.gpu_lock_owners = {"inkaudit"};
        Job lock = mk(12, 200, 1, 1), g4 = mk(13, 1, 1, 0);
        lock.gpu = "pro4000"; lock.owner = "inkaudit"; g4.gpu = "pro4000";
        dec = plan_admission({&g4, &lock}, Usage(), m, lgc);
        fails += dec[0].id != 12 || dec[0].reserves != "pro4000" || !dec[1].first_for.empty() || dec[1].launch ||
                 dec[1].reason != "waiting for gpu pro4000 (kept for job 12, which locks it)";
        /* a job whose slot is full is passed over: the card's next job is the one behind it that can start */
        Job slotted = mk(14, 1, 1, 5), plain = mk(15, 1, 1, 4);
        slotted.gpu = "pro6000"; slotted.slots = {"bottom_up"}; plain.gpu = "pro6000";
        Usage us; us.threads = 5; us.slots["bottom_up"] = 1;
        dec = plan_admission({&cpu, &slotted, &plain}, us, m, gc);
        fails += launched(dec) != std::vector<int64_t>{15} || dec[0].id != 15 || dec[0].first_for != "pro6000";
        /* a job on another machine and a job without a card are never anyone's next */
        Job remote = mk(16, 0.25, 1, 9);
        remote.machine = "worker"; remote.gpu = "pro6000";
        Config rgc = gc;
        rgc.slots["worker_gpu"] = 1;
        remote.slots = {"worker_gpu"};
        dec = plan_admission({&remote, &cpu}, u, m, rgc);
        fails += !dec[0].first_for.empty() || !dec[1].first_for.empty();
        if (fails != f0) std::fprintf(stderr, "  orch admission (idle card first): %d check(s) failed\n", fails - f0);
    }
    std::fprintf(stderr, "  orch admission: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

static bool wait_state(Orchestrator &o, int64_t id, const std::string &want, double seconds)
{
    double end = now_seconds() + seconds;
    while (now_seconds() < end) {
        o.tick();
        if (o.state_of(id) == want) return true;
        sys_sleep(0.05);
    }
    return false;
}

static Json test_spec(const std::string &self_exe, const std::vector<std::string> &args, double mem = 0.25)
{
    Json s = Json::object();
    Json argv = Json::array();
    argv.push(Json::string(self_exe));
    argv.push(Json::string("testchild"));
    for (const auto &a : args) argv.push(Json::string(a));
    s.set("argv", argv);
    Json res = Json::object();
    res.set("mem_gb", Json::number(mem));
    res.set("threads", Json::number(1));
    s.set("resources", res);
    s.set("owner", Json::string("selftest"));
    return s;
}

/* jobs on another machine (2026-10-12): the spec's rules; submit (a machine configs\machines.json lists, its slot
 * added); a run admitted while this box has no thread to spare (the test child stands in for remote_job.py), which
 * takes no thread here, holds the machine's slot and shows in the status; claim and requeue keep the controller's
 * bound. The scratch state is removed after a pass. */
static int machine_jobs_selftest(const std::string &self_exe)
{
    int fails = 0;
    auto check = [&](bool ok, const char *why) { if (!ok) { std::fprintf(stderr, "  orch machine jobs: FAIL %s\n", why); fails++; } };
    auto on_worker = [&](const std::vector<std::string> &args, double mem = 0.25) {
        Json s = test_spec(self_exe, args, mem);
        s.get("resources")->set("machine", Json::string("worker"));
        return s;
    };
    auto refused = [](const Json &s, const char *says) {
        Job j;
        const char *e = job_from_spec(s, j);
        return e && std::string(e).find(says) != std::string::npos;
    };
    {   /* the spec: no card here, a fixed claim of at most 2 GB under a hard cap, not an adopted process, a name */
        Json s = on_worker({"exit", "0"});
        s.get("resources")->set("gpu", Json::string("any"));
        check(refused(s, "takes no card here"), "a card here is refused");
        check(refused(on_worker({"exit", "0"}, 3), "at most 2"), "a claim over 2 GB is refused");
        s = on_worker({"exit", "0"});
        s.get("resources")->set("mem_mode", Json::string("auto"));
        check(refused(s, "no automatic memory"), "automatic memory is refused");
        s = on_worker({"exit", "0"});
        s.set("mem_cap", Json::boolean(false));
        check(refused(s, "hard memory cap"), "a job without its hard cap is refused");
        s = on_worker({"exit", "0"});
        s.set("pid", Json::number(4));
        check(refused(s, "adopted process"), "an adopted process is refused");
        s = on_worker({"exit", "0"});
        s.get("resources")->set("machine", Json::number(1));
        check(refused(s, "machine's name"), "a machine that is not a name is refused");
        Job j, back, here;
        check(!job_from_spec(on_worker({"exit", "0"}), j) && j.machine == "worker", "a good spec");
        j.id = 7;                                  /* a record has the id a submit gives it */
        Json rec = job_to_json(j);
        const char *back_err = job_from_json(rec, back);
        if (back_err) std::fprintf(stderr, "  orch machine jobs: the record does not load: %s\n", back_err);
        check(rec.get("resources")->str("machine") == "worker" && !back_err && back.machine == "worker", "the record keeps the machine");
        check(!job_from_spec(test_spec(self_exe, {"exit", "0"}), here) && here.machine.empty() && !job_to_json(here).get("resources")->get("machine"),
              "a job here names no machine");
    }
    const std::string tmp = sys_temp_dir();
    Config cfg;
    cfg.state_dir = tmp + "orch_machine_jobs_selftest_" + std::to_string(sys_pid());
    cfg.port = 0;
    cfg.memory_reserve_gb = 0.5;
    cfg.cpu_fraction = 1e-6;                      /* one thread for the whole box */
    RemoteMachine worker;
    worker.name = "worker"; worker.ssh = "worker"; worker.slot = "worker_gpu"; worker.arch = "aarch64"; worker.gpus = {"gpu0"};
    cfg.machines.machines = {worker};
    std::string err;
    {
        Orchestrator o;
        if (o.init(cfg, err) != 0) { std::fprintf(stderr, "  orch machine jobs: FAIL init: %s\n", err.c_str()); return fails + 1; }
        Json nosuch = on_worker({"exit", "0"});
        nosuch.get("resources")->set("machine", Json::string("nosuch"));
        check(o.submit(nosuch, err) == -1 && err.find("unknown machine 'nosuch'") != std::string::npos && err.find("lists worker") != std::string::npos,
              "an unknown machine is refused, naming the ones there are");
        /* the box's one thread: a local sleeper takes it, a local job waits for CPU, a worker job starts anyway and the
         * next worker job waits for the machine's slot */
        int64_t sleeper = o.submit(test_spec(self_exe, {"sleep", "60"}), err);
        check(wait_state(o, sleeper, "running", 30), "the local sleeper runs");
        int64_t local = o.submit(test_spec(self_exe, {"exit", "0"}), err);
        int64_t remote = o.submit(on_worker({"sleep", "4"}), err);
        int64_t second = o.submit(on_worker({"exit", "3"}), err);      /* fails: a requeue below may change its claim */
        check(remote > 0 && second > 0, "worker jobs are accepted");
        check(wait_state(o, remote, "running", 30), "a worker job runs while the box has no thread to spare");
        o.tick();
        bool found = false;
        Json rj = o.job_json(remote, found);
        const Json *rs = rj.get("resources");
        const Json *slots = rs ? rs->get("slots") : nullptr;
        check(found && slots && slots->a.size() == 1 && slots->a[0].s == "worker_gpu", "submit added the machine's slot");
        check(rj.str("summary").find("on worker") != std::string::npos, "the summary says where it runs");
        check(o.state_of(local) == "queued" && o.job_json(local, found).str("reason").compare(0, 15, "waiting for CPU") == 0,
              "the local job waits for CPU");
        check(o.state_of(second) == "queued" && o.job_json(second, found).str("reason") == "waiting for slot worker_gpu (machine worker)",
              "the second worker job waits for the machine's slot");
        Json st = o.status();
        const Json *cpu = st.get("cpu"), *ms = st.get("machines");
        check(cpu && cpu->i64("threads_used") == 1, "a running worker job takes no thread here");
        check(ms && ms->a.size() == 1 && ms->a[0].str("name") == "worker" && ms->a[0].str("slot") == "worker_gpu" && ms->a[0].i64("used") == 1 &&
              ms->a[0].i64("capacity") == 1, "the status lists the machine and its slot in use");
        HttpRequest rq;
        rq.method = "POST";
        rq.path = "/api/jobs/" + std::to_string(remote) + "/claim";
        rq.body = "{\"mem_gb\": 3}";
        HttpResponse h = o.handle(rq);
        check(h.status == 400 && h.body.find("at most 2 GB") != std::string::npos, "a claim over 2 GB is refused");
        check(wait_state(o, remote, "succeeded", 30) && wait_state(o, second, "failed", 30), "the worker jobs run one after the other");
        Json opts = Json::object();
        opts.set("mem_gb", Json::number(3));
        check(!o.requeue(second, opts, err) && err.find("at most 2 GB") != std::string::npos, "a requeue over 2 GB is refused");
        if (o.state_of(second) != "failed") std::fprintf(stderr, "  orch machine jobs: the refused requeue moved the job (%s)\n", o.state_of(second).c_str());
        /* what its controller is told: the machine it was admitted for, and its graceful stop file */
        int64_t penv = o.submit(on_worker({"env", "ORCH_MACHINE"}), err);
        Json ps = on_worker({"env", "ORCH_STOP_FILE"});
        std::string stop_path = cfg.state_dir + ORCH_SEP "STOP_x";
        ps.set("stop_file", Json::string(stop_path));
        int64_t senv = o.submit(ps, err);
        check(wait_state(o, penv, "succeeded", 30) && o.job_json(penv, found).str("last_line") == "ORCH_MACHINE=worker", "the job is told its machine");
        check(wait_state(o, senv, "succeeded", 30) && o.job_json(senv, found).str("last_line") == "ORCH_STOP_FILE=" + stop_path,
              "the job is told its stop file");
        check(o.state_of(local) == "queued", "the local job still waits for the box's one thread");
        o.kill(sleeper, err);
        check(wait_state(o, local, "succeeded", 30), "the local job runs once the thread is free");
    }
    if (!fails) {
        std::error_code ec;
        std::filesystem::remove_all(std::filesystem::u8path(cfg.state_dir), ec);
    }
    std::fprintf(stderr, "  orch machine jobs: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

/* true when pid runs no longer, or ends within `seconds` */
static bool pid_ends_within(uint32_t pid, double seconds)
{
    void *h = nullptr;
    uint64_t created = 0;
    if (!pid || proc_external_open(pid, 0, h, created) != 0) return true;
    bool alive = true;
    uint32_t code = 0;
    double end = now_seconds() + seconds;
    while (proc_external_poll(h, alive, code) == 0 && alive && now_seconds() < end) sys_sleep(0.02);
    proc_external_close(h);
    return !alive;
}

static int lifecycle_selftest(const std::string &self_exe)
{
    int fails = 0;
    const std::string tmp = sys_temp_dir();
    Config cfg;
    cfg.state_dir = tmp + "orch_core_selftest_" + std::to_string(sys_pid());
    cfg.memory_reserve_gb = 0.5;
    cfg.port = 0;
    cfg.cores = 8;                                /* cap 6 threads, whatever runs the test (a CI runner has 2 cores) */
    cfg.slots["bottom_up"] = 1;
    std::string err;
    auto spec = [&](const std::vector<std::string> &args, double mem = 0.25) { return test_spec(self_exe, args, mem); };
    {
        Orchestrator o;
        o.init(cfg, err);
        int64_t ok = o.submit(spec({"exit", "0"}), err);
        int64_t bad = o.submit(spec({"exit", "5"}), err);
        Json after_bad = spec({"exit", "0"});
        Json dep = Json::array(); dep.push(Json::number((double)bad));
        after_bad.set("after", dep);
        int64_t blocked = o.submit(after_bad, err);
        Json after_ok = spec({"exit", "0"});
        Json dep2 = Json::array(); dep2.push(Json::number((double)ok));
        after_ok.set("after", dep2);
        int64_t chained = o.submit(after_ok, err);
        fails += !wait_state(o, ok, "succeeded", 30);
        fails += !wait_state(o, bad, "failed", 30);
        fails += !wait_state(o, blocked, "blocked", 30);
        fails += !wait_state(o, chained, "succeeded", 30);
        bool found = false;
        fails += o.job_json(bad, found).i64("exit_code") != 5;
        /* a watcher: the marker line ends the job as succeeded */
        Json w = spec({"print_sleep", "MARKER-LINE", "60"});
        Json watch = Json::array();
        Json wt = Json::object(); wt.set("contains", Json::string("MARKER-LINE")); wt.set("action", Json::string("kill_ok"));
        watch.push(wt);
        w.set("watch", watch);
        int64_t watched = o.submit(w, err);
        fails += !wait_state(o, watched, "succeeded", 30);
        /* cancel */
        int64_t sleeper = o.submit(spec({"sleep", "60"}), err);
        fails += !wait_state(o, sleeper, "running", 30);
        fails += !o.cancel(sleeper, err);
        fails += !wait_state(o, sleeper, "cancelled", 30);
        /* the memory cap */
        /* a job object fails the allocation; a polled cap (POSIX) kills the job that holds it */
        int64_t hog = o.submit(proc_caps().hard_cap ? spec({"alloc", "600"}, 0.05) : spec({"hold", "600", "30"}, 0.05), err);
        fails += !wait_state(o, hog, "failed", 30) || !o.job_json(hog, found).flag("memory_limit_hit");
        /* invalid specs are refused */
        Json broken = Json::object();
        fails += o.submit(broken, err) >= 0;
        /* the API */
        HttpRequest rq; rq.method = "GET"; rq.path = "/api/ping";
        HttpResponse rp = o.handle(rq);
        fails += rp.status != 200 || rp.body.find("vesuvius-orchestrator") == std::string::npos;
        rq.path = "/api/jobs"; rq.params["state"] = "succeeded";
        rp = o.handle(rq);
        Json list;
        fails += rp.status != 200 || json_parse(rp.body, list) || list.a.size() != 3;
        rq.method = "POST"; rq.path = "/api/jobs"; rq.params.clear(); rq.body = spec({"exit", "0"}).dump();
        rp = o.handle(rq);
        Json made;
        fails += rp.status != 201 || json_parse(rp.body, made) || made.i64("id") <= 0;
        fails += !wait_state(o, made.i64("id"), "succeeded", 30);
        rq.method = "GET"; rq.path = "/api/jobs/" + std::to_string(made.i64("id")) + "/log"; rq.body.clear();
        rp = o.handle(rq);
        fails += rp.status != 200 || rp.body.find("testchild exit 0") == std::string::npos;
        Json evs = o.events_since(0, 0);
        fails += evs.get("events") == nullptr || evs.get("events")->a.size() < 10;
    }
    cfg.gpus = {{"pro6000", 1, 96, ""}};
    {   /* an external process: adopted, its tree's commit counted, its GPU busy, settled when it exits; cancel
         * releases it and never kills it; a pid with no process is refused */
        Orchestrator o;
        o.init(cfg, err);
        auto start_child = [&](const std::vector<std::string> &args, ProcChild &c) {
            std::vector<std::string> argv{self_exe, "testchild"};
            argv.insert(argv.end(), args.begin(), args.end());
            return proc_child_start(argv, "", c) == 0;
        };
        auto adopt = [&](uint32_t pid, const char *gpu = "none") {
            Json s = Json::object();
            s.set("pid", Json::number(pid));
            s.set("owner", Json::string("selftest"));
            Json res = Json::object();
            res.set("mem_gb", Json::number(0.5));
            res.set("gpu", Json::string(gpu));
            res.set("slots", Json::array());
            s.set("resources", res);
            return o.submit(s, err);
        };
        ProcChild a, b;
        if (!start_child({"hold", "64", "3"}, a) || !start_child({"sleep", "30"}, b)) fails++;
        else {
            int64_t ida = adopt(a.pid, "pro6000");
            fails += ida < 0 || o.state_of(ida) != "running";
            fails += adopt(a.pid, "pro6000") != ida;      /* adopting the same process again: the same claim */
            Json status_now = o.status();                   /* keep the value: get() points into it */
            const Json *gpus = status_now.get("gpus");
            bool busy = gpus && !gpus->a.empty() && gpus->a[0].flag("busy");
            if (!busy) {
                bool f = false;
                Json jj = o.job_json(ida, f);
                std::fprintf(stderr, "  orch external: the adopted job's GPU reads free (gpu '%s', assigned '%s', state %s, %zu gpus configured; status %s)\n",
                             jj.get("resources") ? jj.get("resources")->str("gpu").c_str() : "?", jj.str("gpu_assigned").c_str(),
                             jj.str("state").c_str(), cfg.gpus.size(), gpus ? gpus->dump().c_str() : "none");
            }
            fails += !busy;
            sys_sleep(1);
            o.tick();
            bool found = false;
            double mem = o.job_json(ida, found).num("mem_now_gb");
            fails += !(mem > 0.04);                           /* 64 MB held */
            fails += !wait_state(o, ida, "succeeded", 30);
            int64_t idb = adopt(b.pid);
            fails += idb < 0 || !o.cancel(idb, err) || o.state_of(idb) != "cancelled";
            fails += proc_child_wait(b, 0);                  /* released, still alive */
            proc_child_kill(b);
            proc_child_wait(b, 5);
            fails += adopt(a.pid) >= 0;                 /* exited: refused */
            if (fails) std::fprintf(stderr, "  orch external: mem %.3f GB, states %s / %s\n", mem, o.state_of(ida).c_str(), o.state_of(idb).c_str());
            proc_child_close(a); proc_child_close(b);
        }
    }
    {   /* a GPU lock and kill (2026-10-08): adopting onto a card a lock job holds is refused ('any' takes the other
         * card); kill terminates an adopted process tree and cancels a waiting job (user: "let me kill a job on the
         * HTML webpage") */
        Config lc = cfg;
        lc.gpu_lock_owners = {"inkaudit"};
        lc.gpus = {{"pro6000", 1, 96, ""}, {"pro4000", 0, 24, ""}};
        Orchestrator o;
        o.init(lc, err);
        auto start_child = [&](const std::vector<std::string> &args, ProcChild &c) {
            std::vector<std::string> argv{self_exe, "testchild"};
            argv.insert(argv.end(), args.begin(), args.end());
            return proc_child_start(argv, "", c) == 0;
        };
        auto adopt_as = [&](uint32_t pid, const char *gpu, const char *owner, std::string &e) {
            Json s = Json::object();
            s.set("pid", Json::number(pid));
            s.set("owner", Json::string(owner));
            Json res = Json::object();
            res.set("mem_gb", Json::number(0.5));
            res.set("gpu", Json::string(gpu));
            s.set("resources", res);
            return o.submit(s, e);
        };
        ProcChild a, b;
        if (!start_child({"sleep", "60"}, a) || !start_child({"sleep", "60"}, b)) fails++;
        else {
            std::string ea, eb, ec, ek;
            int64_t ida = adopt_as(a.pid, "pro6000", "inkaudit", ea);   /* a lock job by its owner */
            int64_t idb = adopt_as(b.pid, "pro6000", "someone", eb);    /* onto the locked card: refused */
            int64_t idc = adopt_as(b.pid, "any", "someone", ec);        /* any: the other card */
            bool found = false;
            Json jc = o.job_json(idc, found);
            Json st = o.status();
            const Json *gpus = st.get("gpus");
            int64_t locked_by = gpus && !gpus->a.empty() ? (int64_t)gpus->a[0].num("locked_by", 0) : 0;
            bool ok = ida > 0 && idb < 0 && eb.find("locked by job " + std::to_string(ida)) != std::string::npos &&
                      idc > 0 && jc.str("gpu_assigned") == "pro4000" && locked_by == ida;
            int n = 0;
            bool killed = o.kill(ida, ek, &n);
            bool gone = proc_child_wait(a, 5);
            ok = ok && killed && n >= 1 && o.state_of(ida) == "cancelled" && gone;
            Json hs = test_spec(self_exe, {"sleep", "4"});
            hs.set("hold", Json::boolean(true));
            int64_t idh = o.submit(hs, err);
            ok = ok && idh > 0 && o.kill(idh, err) && o.state_of(idh) == "cancelled";
            if (!ok)
                std::fprintf(stderr, "  orch lock+kill: ida %lld idb %lld (%s) idc %lld on '%s', locked_by %lld, kill %d n %d gone %d (%s), "
                             "states %s / %s\n", (long long)ida, (long long)idb, eb.c_str(), (long long)idc,
                             jc.str("gpu_assigned").c_str(), (long long)locked_by, (int)killed, n, (int)gone, ek.c_str(),
                             o.state_of(ida).c_str(), o.state_of(idh).c_str());
            fails += !ok;
            o.cancel(idc, err);
            proc_child_kill(a);
            proc_child_kill(b);
            proc_child_wait(a, 5);
            proc_child_wait(b, 5);
            proc_child_close(a); proc_child_close(b);
        }
    }
    {   /* a handover (user, 2026-10-08: "we should be able to swap the orch in live without disrupting workflows"):
         * on a slow disk the records queue up; the handover flushes every one, refuses changes with 503, stops
         * ticking and then exits */
        Orchestrator o;
        o.init(cfg, err);
        bool exited = false;
        o.set_handover_exit([&exited] { exited = true; });
        o.test_writer_delay(0.3);
        Json hs = test_spec(self_exe, {"exit", "0"});
        hs.set("hold", Json::boolean(true));
        hs.set("name", Json::string("submitted just before the handover"));
        int64_t id = o.submit(hs, err);
        HttpRequest rq;
        rq.method = "POST";
        rq.path = "/api/handover";
        HttpResponse r = o.handle(rq);
        Json body;
        json_parse(r.body, body);
        std::string rp = cfg.state_dir + ORCH_SEP "jobs" ORCH_SEP + std::to_string(id) + ".json";
        bool flushed = r.status == 200 && body.flag("flushed") && sys_exists(rp);
        HttpRequest sub;
        sub.method = "POST";
        sub.path = "/api/jobs";
        sub.body = hs.dump();
        HttpResponse r2 = o.handle(sub);
        for (int i = 0; i < 30 && !exited; i++) sys_sleep(0.1);
        bool ok = id > 0 && flushed && r2.status == 503 && exited;
        if (!ok) std::fprintf(stderr, "  orch handover: id %lld status %d flushed %d, then %d, exited %d\n", (long long)id, r.status,
                              (int)flushed, r2.status, (int)exited);
        fails += !ok;
        o.test_writer_delay(0);
    }
    {   /* pre-emption (2026-10-08, user: "...including job pre-emption and GPU lock?"): a lock job waiting for a card
         * that a preemptible job holds stops it and takes the card; the pre-empted job is requeued under its id
         * (attempt 2, its first run kept) and runs again after; a job that is not preemptible is never stopped */
        Config lc = cfg;
        lc.gpu_lock_owners = {"inkaudit"};
        lc.gpus = {{"pro6000", 1, 96, ""}, {"pro4000", 0, 24, ""}};
        Orchestrator o;
        o.init(lc, err);
        auto gspec = [&](const std::vector<std::string> &args, const char *gpu, const char *owner, bool preemptible) {
            Json s = test_spec(self_exe, args);
            Json res = *s.get("resources");
            res.set("gpu", Json::string(gpu));
            s.set("resources", res);
            s.set("owner", Json::string(owner));
            if (preemptible) s.set("preemptible", Json::boolean(true));
            return s;
        };
        int64_t v = o.submit(gspec({"sleep", "60"}, "pro6000", "analysis", true), err);
        bool ok = v > 0 && wait_state(o, v, "running", 20);
        bool found = false;
        Json low_lock = gspec({"sleep", "1"}, "pro6000", "inkaudit", false);
        low_lock.set("priority", Json::number(-5));
        int64_t low = o.submit(low_lock, err);
        o.tick();
        Json lower = o.job_json(low, found);
        ok = ok && low > 0 && o.state_of(v) == "running" && lower.str("state") == "queued" &&
             lower.str("reason").find("higher priority") != std::string::npos;
        o.cancel(low, err);                         /* queued test job: the higher-priority process was never stopped */
        int64_t l = o.submit(gspec({"sleep", "2"}, "pro6000", "inkaudit", false), err);
        ok = ok && l > 0 && wait_state(o, l, "running", 30);       /* it took the card from v */
        Json jv = o.job_json(v, found);
        const Json *at = jv.get("attempts");
        bool requeued = jv.str("state") == "queued" && jv.i64("attempt") == 2 && at && at->a.size() == 1 &&
                        at->a[0].str("reason").find("pre-empted by job " + std::to_string(l)) != std::string::npos;
        ok = ok && requeued && wait_state(o, l, "succeeded", 30) && wait_state(o, v, "running", 30);   /* back after it */
        /* a job that is not preemptible keeps its card: the lock job waits and says why */
        int64_t n = o.submit(gspec({"sleep", "60"}, "pro4000", "other", false), err);
        bool n_runs = n > 0 && wait_state(o, n, "running", 20);
        int64_t l2 = o.submit(gspec({"sleep", "1"}, "pro4000", "inkaudit", false), err);
        for (int i = 0; i < 20; i++) { o.tick(); sys_sleep(0.05); }
        Json jl2 = o.job_json(l2, found);
        bool kept = o.state_of(n) == "running" && jl2.str("state") == "queued" &&
                    jl2.str("reason").find("not preemptible") != std::string::npos;
        if (!(ok && n_runs && kept))
            std::fprintf(stderr, "  orch preempt: ok %d (v %s attempt %lld: %s) n_runs %d kept %d (%s / %s)\n", (int)ok,
                         jv.str("state").c_str(), (long long)jv.i64("attempt"), jv.str("reason").c_str(), (int)n_runs,
                         (int)kept, o.state_of(n).c_str(), jl2.str("reason").c_str());
        fails += !(ok && n_runs && kept);
        /* an adopted process cannot ask to be preemptible */
        Json ad = Json::object();
        ad.set("pid", Json::number(sys_pid()));
        ad.set("preemptible", Json::boolean(true));
        std::string e2;
        fails += o.submit(ad, e2) >= 0;
        for (int64_t x : {v, n, l2}) o.cancel(x, err);
        for (int i = 0; i < 40 && (o.state_of(v) != "cancelled" || o.state_of(n) != "cancelled"); i++) { o.tick(); sys_sleep(0.05); }
    }
    {   /* a restarted orchestrator re-opens a running job and settles it: the first one closes every handle it held
         * (as a process that exits does), so only the shim's own handle keeps the job object */
        int64_t id = 0;
        {
            Orchestrator o;
            o.init(cfg, err);
            id = o.submit(spec({"sleep", "4"}), err);
            fails += !wait_state(o, id, "running", 30);
        }
        Orchestrator again;
        again.init(cfg, err);
        std::string reopened = again.state_of(id);
        bool found = false;
        std::string via = again.job_json(id, found).str("supervision");
        bool settled = wait_state(again, id, "succeeded", 30);
        if (reopened != "running" || via != "job object" || !settled)
            std::fprintf(stderr, "  orch restart: job %lld re-opened as '%s' via '%s', settled %d\n", (long long)id, reopened.c_str(),
                         via.c_str(), settled);
        fails += reopened != "running" || via != "job object" || !settled;
    }
    for (int variant = 0; variant < 2; variant++) {
        /* the job object cannot be re-opened (a shim from before the fix held no handle): the restarted orchestrator
         * follows the job through its shim -- by the recorded pid, then (variant 1, no pid) by its command line */
        int64_t id = 0;
        {
            Orchestrator o;
            o.init(cfg, err);
            id = o.submit(spec({"sleep", "4"}), err);
            fails += !wait_state(o, id, "running", 30);
        }
        std::string path = cfg.state_dir + ORCH_SEP "jobs" ORCH_SEP + std::to_string(id) + ".json", text;
        Json rec;
        if (!store_read(path, text) || json_parse(text, rec)) { fails++; continue; }
        rec.set("job_name", Json::string("Local\\vesuvius_orch_nobody_holds_this"));
        if (variant) rec.set("shim_pid", Json::number(0));
        rec.set("rev", Json::number(1e6));                 /* newer than the journal's copy: this edit is the record */
        store_write_atomic(path, rec.dump(true), err);
        Orchestrator again;
        again.init(cfg, err);
        std::string reopened = again.state_of(id);
        bool found = false;
        std::string via = again.job_json(id, found).str("supervision");
        bool settled = wait_state(again, id, "succeeded", 30);
        if (reopened != "running" || via != "shim process" || !settled)
            std::fprintf(stderr, "  orch shim follow (%s): job %lld re-opened as '%s' via '%s', settled %d\n",
                         variant ? "command line" : "pid", (long long)id, reopened.c_str(), via.c_str(), settled);
        fails += reopened != "running" || via != "shim process" || !settled;
    }
    {   /* a job followed through its shim is still stopped by cancel: its whole tree is terminated */
        int64_t id = 0;
        {
            Orchestrator o;
            o.init(cfg, err);
            id = o.submit(spec({"sleep", "60"}), err);
            fails += !wait_state(o, id, "running", 30);
        }
        std::string path = cfg.state_dir + ORCH_SEP "jobs" ORCH_SEP + std::to_string(id) + ".json", text;
        Json rec;
        if (!store_read(path, text) || json_parse(text, rec)) fails++;
        else {
            rec.set("job_name", Json::string("Local\\vesuvius_orch_nobody_holds_this_either"));
            rec.set("rev", Json::number(1e6));
            store_write_atomic(path, rec.dump(true), err);
            Orchestrator again;
            again.init(cfg, err);
            bool found = false;
            uint32_t shim = (uint32_t)again.job_json(id, found).i64("shim_pid");
            bool cancelled = again.cancel(id, err) && wait_state(again, id, "cancelled", 30);
            bool gone = pid_ends_within(shim, 10);
            if (!cancelled || !gone) std::fprintf(stderr, "  orch shim cancel: cancelled %d, shim gone %d\n", cancelled, gone);
            fails += !cancelled || !gone;
        }
    }
    {   /* status in words: "[orch]" lines in a job's log, reports by id and by pid, an adopted job's own log, summaries */
        Orchestrator o;
        o.init(cfg, err);
        bool found = false;
        int64_t id = o.submit(spec({"lines", "250", "[orch] stage build: compiling", "[orch] progress 3/5", "plain output",
                                    "[2026-10-07 01:50:00] [orch] stage test", "[orch] status 2 of 4 suites", "[orch] progress 50%"}), err);
        bool done = wait_state(o, id, "succeeded", 30);
        Json j = o.job_json(id, found);
        const Json *st = j.get("stages");
        bool lines_ok = done && j.str("stage") == "test" && j.str("status") == "2 of 4 suites" &&
                        std::fabs(j.num("progress") - 0.5) < 1e-9 && st && st->a.size() == 2 && st->a[0].str("name") == "build" &&
                        st->a[0].str("text") == "compiling" && !st->a[0].str("ended").empty() && !st->a[1].str("ended").empty() &&
                        j.str("last_line") == "plain output" && j.str("summary").compare(0, 15, "succeeded after") == 0;
        if (!lines_ok) std::fprintf(stderr, "  orch status lines: %s\n", j.dump().c_str());
        fails += !lines_ok;

        int64_t sl = o.submit(spec({"sleep", "8"}), err);
        fails += !wait_state(o, sl, "running", 30);
        Json rep = Json::object();
        rep.set("stage", Json::string("phase one"));
        rep.set("text", Json::string("warming up"));
        rep.set("progress", Json::number(0.25));
        bool by_id = o.report(sl, 0, rep, err) == sl;
        uint32_t shim = (uint32_t)o.job_json(sl, found).i64("shim_pid");
        uint32_t child = 0;
        /* "running" comes once the shim starts, and the shim forks the command after that (slowly under a
         * sanitizer): wait for the command to appear, up to 5 s */
        for (int k = 0; k < 250 && !child; k++) {
            ProcTable t;
            proc_table(t);
            for (const auto &pp : t.pid_parent) if (pp.second == shim && pp.first != shim) child = pp.first;
            if (!child) sys_sleep(0.02);
        }
        Json rep2 = Json::object();
        rep2.set("text", Json::string("by pid"));
        bool by_pid = child && o.report(0, child, rep2, err) == sl;           /* a process of the job, not its id */
        bool stranger = o.report(0, sys_pid(), rep2, err) < 0;    /* not inside any job */
        Json js = o.job_json(sl, found);
        bool rep_ok = by_id && by_pid && stranger && js.str("stage") == "phase one" && js.str("status") == "by pid" &&
                      std::fabs(js.num("progress") - 0.25) < 1e-9 && js.str("summary").compare(0, 11, "running for") == 0;
        HttpRequest rq; rq.method = "POST"; rq.path = "/api/jobs/" + std::to_string(sl) + "/report"; rq.body = "{\"stage\":\"phase two\"}";
        HttpResponse rp = o.handle(rq);
        Json js2 = o.job_json(sl, found);
        const Json *st2 = js2.get("stages");
        rep_ok = rep_ok && rp.status == 200 && js2.str("stage") == "phase two" && js2.num("progress") < 0 && st2 && st2->a.size() == 2;
        if (!rep_ok) std::fprintf(stderr, "  orch reports: id %d pid %d (child %u) stranger %d: %s\n", by_id, by_pid, child, stranger, js2.dump().c_str());
        fails += !rep_ok;
        o.cancel(sl, err);
        wait_state(o, sl, "cancelled", 30);

        std::string logp = cfg.state_dir + ORCH_SEP "adopted_status.log";
        FILE *lf = sys_fopen(logp, "wb");
        if (lf) { std::fputs("old line\n[orch] stage adopted: hello\n", lf); std::fclose(lf); }
        ProcChild pi;
        if (!lf || proc_child_start({self_exe, "testchild", "sleep", "20"}, "", pi) != 0) fails++;
        else {
            Json s = Json::object();
            s.set("pid", Json::number(pi.pid));
            s.set("owner", Json::string("selftest"));
            s.set("log", Json::string(logp));
            Json res = Json::object();
            res.set("mem_gb", Json::number(0.25));
            s.set("resources", res);
            int64_t ext = o.submit(s, err);
            o.tick();
            Json e1 = o.job_json(ext, found);
            lf = sys_fopen(logp, "ab");
            if (lf) { std::fputs("[orch] status later\n", lf); std::fclose(lf); }
            o.tick();
            Json e2 = o.job_json(ext, found);
            bool ext_ok = e1.str("stage") == "adopted" && e1.str("status") == "hello" && e1.str("last_line") == "old line" &&
                          e2.str("status") == "later" && e2.str("summary").find("adopted process") != std::string::npos;
            if (!ext_ok) std::fprintf(stderr, "  orch adopted log: %s | %s\n", e1.dump().c_str(), e2.dump().c_str());
            fails += !ext_ok;
            o.cancel(ext, err);
            proc_child_kill(pi);
            proc_child_wait(pi, 5);
            proc_child_close(pi);
        }
        Json h = spec({"exit", "0"});
        h.set("hold", Json::boolean(true));
        int64_t hid = o.submit(h, err);
        bool held_ok = o.job_json(hid, found).str("summary") == "held until someone releases it";
        if (!held_ok) std::fprintf(stderr, "  orch summary (held): %s\n", o.job_json(hid, found).str("summary").c_str());
        fails += !held_ok;
        o.cancel(hid, err);
    }
    {   /* the dashboard page and the list's resource fields */
        Orchestrator o;
        o.init(cfg, err);
        HttpRequest rq; rq.method = "GET"; rq.path = "/";
        HttpResponse rp = o.handle(rq);
        bool page = rp.status == 200 && rp.content_type.find("text/html") == 0 &&
                    rp.body.find("<title>Orchestrator</title>") != std::string::npos && rp.body.find("/api/jobs") != std::string::npos;
        Json s = spec({"exit", "0"});
        Json res = Json::object();
        res.set("mem_gb", Json::number(0.25));
        res.set("gpu", Json::string("pro6000"));
        Json slots = Json::array(); slots.push(Json::string("bottom_up"));
        res.set("slots", slots);
        s.set("resources", res);
        int64_t id = o.submit(s, err);
        wait_state(o, id, "succeeded", 30);
        rq.path = "/api/jobs";
        rp = o.handle(rq);
        Json list;
        bool fields = rp.status == 200 && !json_parse(rp.body, list) && !list.a.empty() && list.a[0].str("gpu") == "pro6000" &&
                      list.a[0].get("slots") && list.a[0].get("slots")->a.size() == 1;
        if (!page || !fields) std::fprintf(stderr, "  orch dashboard: page %d, list fields %d\n", page, fields);
        fails += !page || !fields;
    }
    std::fprintf(stderr, "  orch lifecycle: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

/* a record as a previous orchestrator left it when the machine went down under it: running, started long before this
 * boot, its job object and shim gone, no exit file */
static void write_dead_running(const Config &cfg, int64_t id, const std::string &self_exe, const std::string &on_reboot, int interruptions,
                               const std::string &state = "running")
{
    Job j;
    job_from_spec(test_spec(self_exe, {"exit", "0"}), j);
    j.id = id;
    j.name = "dead " + std::to_string(id);
    j.state = state;
    j.submitted = "2020-01-01T00:00:00Z";
    j.started = "2020-01-01T00:00:01Z";
    j.job_name = "Local\\vesuvius_orch_gone_" + std::to_string(sys_pid()) + "_" + std::to_string(id);
    j.exit_path = cfg.state_dir + ORCH_SEP "exits" ORCH_SEP "gone_" + std::to_string(id) + ".json";
    j.log_path = cfg.state_dir + ORCH_SEP "logs" ORCH_SEP + std::to_string(id) + ".log";
    j.on_reboot = on_reboot;
    j.reboot_interruptions = interruptions;
    j.rev = 1000000;                                   /* newer than any journal copy: this is what the crash left */
    std::string err;
    store_write_atomic(cfg.state_dir + ORCH_SEP "jobs" ORCH_SEP + std::to_string(id) + ".json", job_to_json(j).dump(true), err);
}

/* the 2026-10-08 failures, each made again on purpose: a zero-filled record, an archived queue, a reboot under running
 * jobs (with dependents), a failure chain to requeue, retried submits, a lost record write, a stalled scheduler and a
 * slow disk */
static int recovery_selftest(const std::string &self_exe)
{
    int fails = 0;
    const std::string tmp = sys_temp_dir();
    Config cfg;
    cfg.state_dir = tmp + "orch_recovery_selftest_" + std::to_string(sys_pid());
    cfg.memory_reserve_gb = 0.5;
    cfg.port = 0;
    cfg.cores = 8;                                /* cap 6 threads, whatever runs the test */
    cfg.recovery_hold_s = 0;
    cfg.api_read_wait_s = 0.3;
    cfg.api_write_wait_s = 0.5;
    std::string err;
    auto spec = [&](const std::vector<std::string> &args) { return test_spec(self_exe, args); };
    auto rec_path = [&](int64_t id) { return cfg.state_dir + ORCH_SEP "jobs" ORCH_SEP + std::to_string(id) + ".json"; };
    auto check = [&](bool ok, const char *what, const std::string &detail = std::string()) {
        if (!ok) { std::fprintf(stderr, "  orch recovery: %s %s\n", what, detail.c_str()); fails++; }
    };
    int64_t held = 0, ghost = 900;
    {   /* a zero-filled record (the outage's jobs/273.json): set aside, rebuilt from the journal, its id never reused;
         * a zero-filled record the journal has no copy of becomes a stub that still holds its id */
        {
            Orchestrator o;
            o.init(cfg, err);
            Json h = spec({"exit", "0"});
            h.set("hold", Json::boolean(true));
            h.set("name", Json::string("held through a torn write"));
            held = o.submit(h, err);
        }
        std::string zeros(3072, '\0');
        store_write_atomic(rec_path(held), zeros, err);
        store_write_atomic(rec_path(ghost), zeros, err);
        Orchestrator o;
        o.init(cfg, err);
        bool found = false;
        Json j = o.job_json(held, found);
        check(found && j.str("state") == "held" && j.str("name") == "held through a torn write", "torn record not rebuilt", j.dump());
        Json g = o.job_json(ghost, found);
        check(found && g.str("state") == "lost" && g.get("argv") && g.get("argv")->a.empty(), "torn record without a copy: no stub", g.dump());
        check(!list_names(cfg.state_dir + ORCH_SEP "jobs" ORCH_SEP "corrupt", "*").empty(), "torn records not set aside");
        int64_t next = o.submit(spec({"exit", "0"}), err);
        check(next > ghost, "an unreadable record's id was handed out again", std::to_string(next));
        std::string why;
        check(!o.requeue(ghost, Json::object(), why) && why.find("unknown") != std::string::npos, "a stub without a command was requeued");
        Json st = o.status();
        const Json *r = st.get("recovery");
        check(r && r->get("rebuilt") && r->get("rebuilt")->a.size() == 2, "the recovery report misses the rebuilt records", r ? r->dump() : "");
        o.cancel(held, err);
    }
    {   /* a record that never reached the disk (the writer was behind when the serve stopped) is rebuilt from the
         * journal when it is newer than every record file; an older one without a file was removed on purpose */
        int64_t gone = 0, later = 0, fresh = 0;
        {
            Orchestrator o;
            o.init(cfg, err);
            auto held_spec = [&](const char *name) {
                Json h = spec({"exit", "0"});
                h.set("hold", Json::boolean(true));
                h.set("name", Json::string(name));
                return h;
            };
            gone = o.submit(held_spec("archived on purpose"), err);
            later = o.submit(held_spec("written"), err);
            fresh = o.submit(held_spec("submitted just before the stop"), err);
            o.flush_files(10);
        }
        sys_remove_file(rec_path(gone));
        sys_remove_file(rec_path(fresh));
        Orchestrator o;
        o.init(cfg, err);
        bool found = false;
        o.job_json(gone, found);
        check(!found, "a job archived on purpose came back from the journal", std::to_string(gone));
        Json f = o.job_json(fresh, found);
        check(found && f.str("state") == "held" && f.str("name") == "submitted just before the stop" && f.get("argv") &&
              !f.get("argv")->a.empty(), "a job whose record never reached the disk was not rebuilt", f.dump());
        check(o.submit(spec({"exit", "0"}), err) > fresh, "a rebuilt job's id was handed out again");
        for (int64_t x : {later, fresh}) o.cancel(x, err);
    }
    {   /* the queue archived away (the 13:50 "nuke"): ids and the event seq continue from the state file */
        int64_t last = 0, seq = 0;
        {
            Orchestrator o;
            o.init(cfg, err);
            last = o.submit(spec({"exit", "0"}), err);
            seq = o.status().i64("event_seq");
        }
        std::string arch = cfg.state_dir + "_archive";
        make_dirs(arch + ORCH_SEP "jobs");
        for (const std::string &n : list_names(cfg.state_dir + ORCH_SEP "jobs", "*.json"))
            sys_rename(cfg.state_dir + ORCH_SEP "jobs" ORCH_SEP + n, arch + ORCH_SEP "jobs" ORCH_SEP + n, false, false, err);
        sys_rename(cfg.state_dir + ORCH_SEP "events.jsonl", arch + ORCH_SEP "events.jsonl", false, false, err);
        Orchestrator o;
        o.init(cfg, err);
        int64_t id = o.submit(spec({"exit", "0"}), err);
        Json evs = o.events_since(seq + 1000, 0);           /* a client's seq from before: reset, everything kept */
        check(id > last, "ids restarted after the queue was archived", std::to_string(id) + " <= " + std::to_string(last));
        check(o.status().i64("event_seq") > seq, "the event seq restarted");
        check(evs.flag("reset") && evs.get("events") && !evs.get("events")->a.empty(), "a seq from before the reset is not flagged");
        o.cancel(id, err);
    }
    int64_t dead = 0, auto_rq = 0, looping = 0, stopping = 0, dependent = 0;
    {   /* the reboot: jobs that were running are interrupted, not lost; their dependents wait instead of blocking;
         * on_reboot requeue runs one again under its id, until reboots in a row look like a crash loop */
        {
            Orchestrator o;
            o.init(cfg, err);
            dead = o.submit(spec({"exit", "0"}), err);    /* ids reserved; their records are replaced below */
            auto_rq = o.submit(spec({"exit", "0"}), err);
            looping = o.submit(spec({"exit", "0"}), err);
            stopping = o.submit(spec({"exit", "0"}), err);
            for (int64_t x : {dead, auto_rq, looping, stopping}) o.cancel(x, err);
            Json d = spec({"exit", "0"});
            Json after = Json::array();
            after.push(Json::number((double)dead));
            d.set("after", after);
            d.set("hold", Json::boolean(true));
            dependent = o.submit(d, err);
        }
        write_dead_running(cfg, dead, self_exe, "", 0);
        write_dead_running(cfg, auto_rq, self_exe, "requeue", 0);
        write_dead_running(cfg, looping, self_exe, "requeue", cfg.max_reboot_requeues);
        write_dead_running(cfg, stopping, self_exe, "requeue", 0, "stopping");
        cfg.recovery_hold_s = 30;
        Orchestrator o;
        o.init(cfg, err);
        bool found = false;
        Json d = o.job_json(dead, found);
        check(d.str("state") == "interrupted" && d.str("reason").find("requeue it") != std::string::npos, "a job running at the reboot is not interrupted", d.dump());
        Json a = o.job_json(auto_rq, found);
        check(a.str("state") == "queued" && a.i64("attempt") == 2 && a.get("attempts") && a.get("attempts")->a.size() == 1 &&
              a.get("attempts")->a[0].str("state") == "interrupted", "on_reboot requeue did not requeue", a.dump());
        Json l = o.job_json(looping, found);
        check(l.str("state") == "interrupted" && l.str("reason").find("reboots in a row") != std::string::npos, "the crash-loop guard did not hold", l.dump());
        Json s = o.job_json(stopping, found);
        check(s.str("state") == "interrupted", "a stopping job was requeued automatically", s.dump());
        Json st = o.status();
        check(st.flag("paused") && !st.str("hold_until").empty(), "no recovery hold after a reboot", st.dump());
        o.tick();
        check(o.state_of(auto_rq) == "queued", "a job was admitted during the recovery hold");
        HttpRequest rq; rq.method = "POST"; rq.path = "/api/jobs/" + std::to_string(dependent) + "/release";
        check(o.handle(rq).status == 200, "release failed");
        o.set_paused(false);                               /* resume: ends the hold */
        check(wait_state(o, auto_rq, "succeeded", 30), "the requeued job did not run");
        o.tick();
        Json dj = o.job_json(dependent, found);
        check(dj.str("state") == "queued" && dj.str("reason").find("interrupted") != std::string::npos, "the dependent did not wait", dj.dump());
        Json opts = Json::object();
        opts.set("reason", Json::string("selftest"));
        check(o.requeue(dead, opts, err), "requeue refused", err);
        check(wait_state(o, dead, "succeeded", 30) && wait_state(o, dependent, "succeeded", 30), "requeue in place did not unblock its dependent");
        Json dd = o.job_json(dead, found);
        check(dd.i64("attempt") == 2 && dd.str("exit_path").find("_a2.json") != std::string::npos, "the second attempt has no exit file of its own", dd.dump());
        HttpRequest lg; lg.method = "GET"; lg.path = "/api/jobs/" + std::to_string(dead) + "/log";
        check(o.handle(lg).body.find("attempt 2 of job") != std::string::npos, "the log has no attempt banner");
        o.cancel(looping, err);
        o.cancel(stopping, err);
        cfg.recovery_hold_s = 0;
    }
    {   /* a failure chain: requeue the failed job and its blocked dependents come back; requeue refuses what it should */
        Orchestrator o;
        o.init(cfg, err);
        std::string flag = cfg.state_dir + ORCH_SEP "once_" + std::to_string(sys_ticks());
        int64_t a = o.submit(spec({"once", flag}), err);           /* fails the first time, succeeds the second */
        Json b = spec({"exit", "0"});
        Json ab = Json::array(); ab.push(Json::number((double)a)); b.set("after", ab);
        int64_t bid = o.submit(b, err);
        Json c = spec({"exit", "0"});
        Json bc = Json::array(); bc.push(Json::number((double)bid)); c.set("after", bc);
        int64_t cid = o.submit(c, err);
        check(wait_state(o, a, "failed", 30) && wait_state(o, cid, "blocked", 30) && o.state_of(bid) == "blocked", "the chain did not block");
        check(o.requeue(a, Json::object(), err) && o.state_of(bid) == "queued" && o.state_of(cid) == "queued", "blocked dependents did not come back", err);
        check(wait_state(o, cid, "succeeded", 30), "the requeued chain did not finish");
        std::string why;
        check(!o.requeue(a, Json::object(), why) && why.find("succeeded") != std::string::npos, "a succeeded job was requeued");
        int64_t run = o.submit(spec({"sleep", "30"}), err);
        check(wait_state(o, run, "running", 30) && !o.requeue(run, Json::object(), why), "a running job was requeued");
        o.cancel(run, err);
        wait_state(o, run, "cancelled", 30);
        Json opts = Json::object();
        Json none = Json::array();
        opts.set("after", none);
        opts.set("mem_gb", Json::number(0.3));
        opts.set("hold", Json::boolean(true));
        check(o.requeue(run, opts, err) && o.state_of(run) == "held", "requeue with options", err);
        bool found = false;
        check(std::fabs(o.job_json(run, found).get("resources")->num("mem_gb") - 0.3) < 1e-9, "requeue did not take the new claim");
        o.cancel(run, err);
    }
    {   /* idempotent submits: the same submit_key is the same job, before and after a restart */
        int64_t first = 0;
        {
            Orchestrator o;
            o.init(cfg, err);
            Json s = spec({"exit", "0"});
            s.set("submit_key", Json::string("selftest-key-1"));
            s.set("hold", Json::boolean(true));
            bool dup = true;
            first = o.submit(s, err, &dup);
            check(first > 0 && !dup, "a first submit read as a duplicate");
            HttpRequest rq; rq.method = "POST"; rq.path = "/api/jobs"; rq.body = s.dump();
            HttpResponse rp = o.handle(rq);
            Json r;
            check(rp.status == 200 && !json_parse(rp.body, r) && r.i64("id") == first && r.flag("duplicate"), "a retried submit made a new job", rp.body);
        }
        Orchestrator o;
        o.init(cfg, err);
        Json s = spec({"exit", "0"});
        s.set("submit_key", Json::string("selftest-key-1"));
        bool dup = false;
        check(o.submit(s, err, &dup) == first && dup, "the submit key was forgotten by a restart");
        o.cancel(first, err);
    }
    {   /* a record write lost after a launch (the record still says queued): the job object, or the exit file, wins */
        int64_t live = 0, done = 0;
        {
            Orchestrator o;
            o.init(cfg, err);
            live = o.submit(spec({"sleep", "4"}), err);
            done = o.submit(spec({"exit", "0"}), err);
            check(wait_state(o, live, "running", 30) && wait_state(o, done, "succeeded", 30), "setup");
        }
        for (int64_t id : {live, done}) {
            std::string text;
            Json rec;
            if (store_read(rec_path(id), text) && !json_parse(text, rec)) {
                rec.set("state", Json::string("queued"));
                rec.set("rev", Json::number(1e6));
                store_write_atomic(rec_path(id), rec.dump(true), err);
            }
        }
        /* the journal's copies are older than these edits (rev): the edited records stand, as a lost write leaves them */
        Orchestrator o;
        o.init(cfg, err);
        check(o.state_of(live) == "running", "a running job whose record said queued was not re-opened", o.state_of(live));
        check(o.state_of(done) == "succeeded", "a finished job whose record said queued was not settled", o.state_of(done));
        check(wait_state(o, live, "succeeded", 30), "the re-opened job did not settle");
    }
    {   /* the journal is the write-ahead copy: a record that lags it (its last write lost) is replaced by the newer copy */
        int64_t id = 0;
        std::string old_text;
        {
            Orchestrator o;
            o.init(cfg, err);
            Json h = spec({"exit", "0"});
            h.set("hold", Json::boolean(true));
            id = o.submit(h, err);
            o.flush_files(10);
            store_read(rec_path(id), old_text);
            o.cancel(id, err);
        }
        store_write_atomic(rec_path(id), old_text, err);   /* the cancel's record write "lost" */
        Orchestrator o;
        o.init(cfg, err);
        check(o.state_of(id) == "cancelled", "a record that lagged the journal was kept", o.state_of(id));
    }
    {   /* a stalled scheduler: reads answer from the snapshot, changes are refused (503) before a client gives up, and a
         * slow disk never slows the API */
        Orchestrator o;
        o.init(cfg, err);
        Json h = spec({"exit", "0"});
        h.set("hold", Json::boolean(true));
        int64_t id = o.submit(h, err);
        o.tick();
        sys_sleep(1.1);
        o.tick();                                          /* a fresh snapshot */
        std::thread stall([&] { o.test_hold_lock(2.5); });
        sys_sleep(0.2);
        double t0 = now_seconds();
        HttpRequest rq; rq.method = "GET"; rq.path = "/api/jobs/" + std::to_string(id);
        HttpResponse rp = o.handle(rq);
        double read_s = now_seconds() - t0;
        check(rp.status == 200 && rp.headers.find("X-Orch-Stale") != std::string::npos && read_s < 1.5, "a read waited on a stalled scheduler",
              std::to_string(rp.status) + " " + std::to_string(read_s) + " s");
        HttpRequest st; st.method = "GET"; st.path = "/api/status";
        check(o.handle(st).status == 200, "status failed during a stall");
        t0 = now_seconds();
        HttpRequest post; post.method = "POST"; post.path = "/api/jobs"; post.body = spec({"exit", "0"}).dump();
        HttpResponse busy = o.handle(post);
        double write_s = now_seconds() - t0;
        check(busy.status == 503 && write_s < 1.5 && busy.body.find("selftest: holding") != std::string::npos, "a change during a stall was not refused",
              std::to_string(busy.status) + " " + busy.body);
        stall.join();
        HttpRequest list; list.method = "GET"; list.path = "/api/jobs";
        Json all;
        check(!json_parse(o.handle(list).body, all) && all.a.size() > 0 && all.a[0].i64("id") == id, "the refused submit made a job anyway");
        o.test_writer_delay(1.0);
        t0 = now_seconds();
        for (int k = 0; k < 5; k++) { HttpRequest x; x.method = "POST"; x.path = "/api/jobs/" + std::to_string(id) + "/priority"; x.params["value"] = std::to_string(k); o.handle(x); }
        double api_s = now_seconds() - t0;
        Json hs = o.status();
        check(api_s < 1.0 && hs.get("health") && hs.get("health")->get("writer")->num("backlog") > 0, "the API waited on a slow disk",
              std::to_string(api_s) + " s");
        o.test_writer_delay(0);
        check(o.flush_files(30), "the writer did not catch up");
        o.cancel(id, err);
    }
    {   /* pause survives a restart */
        {
            Orchestrator o;
            o.init(cfg, err);
            o.set_paused(true, "selftest pause");
        }
        Orchestrator o;
        o.init(cfg, err);
        Json st = o.status();
        check(st.flag("paused") && st.str("paused_reason") == "selftest pause", "the pause was forgotten by a restart", st.dump());
        o.set_paused(false);
    }
    std::fprintf(stderr, "  orch recovery: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

static int status_selftest()
{
    int fails = 0;
    struct { const char *in; double want; } cases[] = {
        {"0.42", 0.42}, {"42%", 0.42}, {"3/7", 3.0 / 7.0}, {" 7/7 ", 1.0}, {"9/7", 1.0}, {"abc", -1}, {"1.5", -1}, {"", -1}, {"50 %", 0.5},
    };
    for (const auto &c : cases) {
        double got = parse_progress(c.in);
        if (std::fabs(got - c.want) > 1e-9) { std::fprintf(stderr, "  orch status: progress '%s' -> %g, want %g\n", c.in, got, c.want); fails++; }
    }
    fails += human_duration(42) != "42 s" || human_duration(600) != "10 min" || human_duration(7500) != "2 h 05 min";
    fails += iso_epoch("1970-01-02T00:00:00Z") != 86400.0;
    fails += iso_from_epoch(86400) != "1970-01-02T00:00:00Z";
    fails += clip_text(std::string("a\x01" "b"), 10) != "ab";
    fails += reason_kind("waiting for memory: needs 200.0 GB, 15.1 GB available") != "waiting for memory";
    bool tmp = false;
    fails += record_id("273.json", tmp) != 273 || tmp || record_id("273.json.tmp", tmp) != 273 || !tmp || record_id("x273.json", tmp) != 0 ||
             record_id("273.json.bak", tmp) != 0 || leading_id("12_a2.json") != 12 || leading_id("log") != 0;
    std::fprintf(stderr, "  orch status: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

/* config_load: the cards come from the machine file first, else the config's own gpus; a relative state_dir is under
 * the repo root; a card no machine has is refused at submit (2026-10-10, the machine file) */
int config_selftest()
{
    int fails = 0;
    const std::string tmp = sys_temp_dir();
    std::string root = tmp + "orch_config_selftest_" + std::to_string(sys_pid());
    std::string cdir = root + ORCH_SEP "configs", odir = cdir + ORCH_SEP "orchestrator", cpath = odir + ORCH_SEP "orchestrator.json", mpath = cdir + ORCH_SEP "machine.json";
    make_dirs(odir);
    std::string err;
    store_write_atomic(cpath, "{\"state_dir\": \"output/orch\", \"gpus\": [{\"name\": \"own\", \"index\": 3, \"memory_gb\": 8}]}", err);
    {
        Config cfg;
        const char *e = config_load(cpath, cfg);
        fails += e != nullptr || cfg.root != root || cfg.state_dir != root + ORCH_SEP "output/orch" || cfg.gpus.size() != 1 || cfg.gpus[0].name != "own" ||
                 cfg.gpus[0].index != 3 || cfg.gpus_source != cpath;
        if (e) std::fprintf(stderr, "  orch config: own gpus: %s\n", e);
    }
    store_write_atomic(mpath, "{\"gpus\": [{\"name\": \"pro6000\", \"index\": 1, \"memory_gb\": 96}, {\"name\": \"pro4000\", \"index\": 0, \"memory_gb\": 24}],"
                              " \"roles\": {\"annotation\": \"pro6000\", \"explain\": \"pro4000\"}}", err);
    {
        Config cfg;
        const char *e = config_load(cpath, cfg);
        fails += e != nullptr || cfg.gpus.size() != 2 || cfg.gpus[0].name != "pro6000" || cfg.gpus[0].index != 1 || cfg.gpus[1].name != "pro4000" ||
                 cfg.gpus_source != mpath;
        if (e) std::fprintf(stderr, "  orch config: machine file: %s\n", e);
        /* a submit naming a card this machine does not have is refused with the cards it has; any is fine */
        cfg.state_dir = root + ORCH_SEP "state";
        cfg.port = 0;
        Orchestrator o;
        o.init(cfg, err);
        Json s = Json::object();
        s.set("name", Json::string("x"));
        Json argv = Json::array();
        argv.push(Json::string("cmd.exe"));
        s.set("argv", argv);
        Json res = Json::object();
        res.set("gpu", Json::string("nosuch"));
        s.set("resources", res);
        fails += o.submit(s, err) != -1 || err.find("unknown gpu 'nosuch'") == std::string::npos || err.find("pro6000, pro4000") == std::string::npos;
        res.set("gpu", Json::string("any"));
        s.set("resources", res);
        fails += o.submit(s, err) <= 0;
    }
    /* the other machines, configs\machines.json (2026-10-12): read beside the config; a broken file does not fail the
     * config (a new engine must start in a handover) -- machines_error says why, and a job naming a machine is refused */
    std::string mspath = cdir + ORCH_SEP "machines.json";
    store_write_atomic(mspath, "{\"machines\": {\"worker\": {\"ssh\": \"worker\", \"slot\": \"worker_gpu\", \"arch\": \"aarch64\"}}}", err);
    {
        int f0 = fails;
        Config cfg;
        const char *e = config_load(cpath, cfg);
        fails += e != nullptr || cfg.machines.machines.size() != 1 || cfg.machines.path != mspath || !cfg.machines_error.empty() ||
                 !machines_find(cfg.machines, "worker");
        store_write_atomic(mspath, "{\"machines\": {", err);
        Config broken;
        e = config_load(cpath, broken);
        fails += e != nullptr || !broken.machines.machines.empty() || broken.machines_error.find("machines.json") == std::string::npos;
        broken.state_dir = root + ORCH_SEP "state_machines";
        broken.port = 0;
        Orchestrator o;
        o.init(broken, err);
        Json s = Json::object();
        Json argv = Json::array();
        argv.push(Json::string("cmd.exe"));
        s.set("argv", argv);
        Json res = Json::object();
        res.set("machine", Json::string("worker"));
        res.set("mem_gb", Json::number(0.25));
        s.set("resources", res);
        fails += o.submit(s, err) != -1 || err.find("could not be read") == std::string::npos;
        std::remove(mspath.c_str());
        if (fails != f0) std::fprintf(stderr, "  orch config: the machines file: %d check(s) failed (%s)\n", fails - f0, err.c_str());
    }
    store_write_atomic(cpath, "{\"state_dir\": \"D:/abs\", \"machine\": \"none\", \"gpus\": [{\"name\": \"own\", \"index\": 3}]}", err);
    {
        Config cfg;
        const char *e = config_load(cpath, cfg);
        fails += e != nullptr || cfg.gpus.size() != 1 || cfg.gpus[0].name != "own" || cfg.state_dir != "D:/abs" || cfg.gpus_source != cpath;
    }
    store_write_atomic(cpath, "{\"state_dir\": \"output/orch\"}", err);
    store_write_atomic(mpath, "{\"gpus\": [", err);
    {
        Config cfg;
        const char *e = config_load(cpath, cfg);
        fails += e == nullptr || std::string(e).find("machine.json") == std::string::npos;
    }
    std::fprintf(stderr, "  orch config selftest: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

static int memory_board_selftest(const std::string &self_exe)
{
    int fails = 0;
    auto check = [&](bool ok, const char *why) { if (!ok) { std::fprintf(stderr, "  memory/board: %s\n", why); fails++; } };
    const std::string tmp = sys_temp_dir();
    Config cfg;
    cfg.state_dir = tmp + "orch_memory_board_" + std::to_string(sys_pid());
    cfg.memory_reserve_gb = 0.5;                  /* the default 24 GB is more than a CI runner has (7 GB) */
    cfg.port = 0; cfg.start_paused = true; cfg.recovery_hold_s = 0;
    cfg.api_read_wait_s = 0.05; cfg.api_write_wait_s = 0.05;
    std::string err;
    make_dirs(cfg.state_dir + ORCH_SEP "jobs");
    auto spec = [&](bool automatic, const std::string &key = "test-workload") {
        Json s = test_spec(self_exe, {"hold", "16", "2"});
        s.set("hold", Json::boolean(true));
        Json *r = s.get("resources");
        r->set("mem_gb", Json::number(2));
        r->set("mem_mode", Json::string(automatic ? "auto" : "manual"));
        r->set("mem_key", Json::string(key));
        return s;
    };
    // Seed real job records, not a private predictor state: restart must recover
    // the same estimate without counting a record and its journal copy twice.
    for (int n = 1; n <= 3; n++) {
        Job j; job_from_spec(spec(false), j); j.id = n;
        j.state = "succeeded"; j.reason = "exit 0"; j.exit_code = 0;
        j.started = iso_from_epoch((double)time(nullptr) - 1200 - n * 100);
        j.ended = iso_from_epoch((double)time(nullptr) - 100 - n * 100);
        j.mem_peak_gb = 0.4;
        check(store_write_atomic(cfg.state_dir + ORCH_SEP "jobs" ORCH_SEP + std::to_string(n) + ".json", job_to_json(j).dump(), err), "seed write");
    }
    int64_t automatic = 0, first_message = 0, reply_id = 0, failed_run = 0;
    Json message = Json::object();
    message.set("author", Json::string("codex-test")); message.set("to", Json::string("claude-test"));
    message.set("topic", Json::string("sweep")); message.set("text", Json::string("line one\n<script>plain text</script>"));
    message.set("message_key", Json::string("test-message-1"));
    auto post = [&](Orchestrator &o, const Json &m) { HttpRequest r; r.method = "POST"; r.path = "/api/board"; r.body = m.dump(); return o.handle(r); };
    auto read = [&](Orchestrator &o, const std::map<std::string, std::string> &params) {
        HttpRequest r; r.method = "GET"; r.path = "/api/board"; r.params = params;
        Json out; json_parse(o.handle(r).body, out); return out;
    };
    {
        Orchestrator o; check(o.init(cfg, err) == 0, "init");
        automatic = o.submit(spec(true), err);
        int64_t manual = o.submit(spec(false), err);
        int64_t different = o.submit(spec(true, "different-size"), err);
        bool found = false;
        Json a = o.job_json(automatic, found), m = o.job_json(manual, found), d = o.job_json(different, found);
        check(std::fabs(a.get("resources")->num("mem_gb") - 0.44) < 1e-9, "auto admission did not use history");
        check(m.get("resources")->num("mem_gb") == 2 && m.get("memory_prediction")->flag("ready"), "manual claim changed or recommendation absent");
        check(d.get("resources")->num("mem_gb") == 2 && !d.get("memory_prediction")->flag("ready"), "unrelated workloads shared history");
        Json bounded = spec(true); bounded.set("hold", Json::boolean(false)); bounded.get("resources")->set("mem_max_gb", Json::number(0.3));
        int64_t cap = o.submit(bounded, err);
        o.set_paused(false); o.tick();
        check(o.state_of(cap) == "queued" && o.job_json(cap, found).str("reason").find("mem_max_gb") != std::string::npos, "unsafe bounded estimate was launched");
        HttpRequest memory; memory.method = "POST"; memory.path = "/api/jobs/" + std::to_string(cap) + "/memory";
        memory.body = "{\"mem_max_gb\":1}";
        check(o.handle(memory).status == 200 && o.state_of(cap) == "queued", "waiting bound cannot be changed in place");
        HttpRequest hold; hold.method = "POST"; hold.path = "/api/jobs/" + std::to_string(cap) + "/hold"; o.handle(hold);
        memory.body = "{\"mem_max_gb\":-1}";
        check(o.handle(memory).status == 400 && o.job_json(cap, found).get("resources")->num("mem_max_gb") == 1, "invalid update partially changed a job");
        memory.body = "{\"mem_key\":\"renamed-workload\"}";
        {
            bool edited = o.handle(memory).status == 200;
            Json ej = o.job_json(cap, found);
            check(edited && ej.get("cpu") && ej.get("cpu")->str("key") == "workload:renamed-workload",
                  "a waiting job's CPU autopilot key follows its edited mem_key");
        }
        HttpRequest release; release.method = "POST"; release.path = "/api/jobs/" + std::to_string(automatic) + "/release";
        o.handle(release); o.tick(); a = o.job_json(automatic, found);
        check(a.str("state") == "running" && std::fabs(a.num("mem_limit_gb") - 0.484) < 1e-6, "predicted reservation and actual hard cap differ");
        memory.path = "/api/jobs/" + std::to_string(automatic) + "/memory"; memory.body = "{\"mem_gb\":3}";
        check(o.handle(memory).status == 409, "active job accepted memory policy change");
        check(wait_state(o, automatic, "succeeded", 20), "automatic job did not finish normally");
        a = o.job_json(automatic, found);
        check(a.i64("attempt") == 1 && std::fabs(a.get("resources")->num("mem_gb") - 0.44) < 1e-9, "predictor changed or retried an active run");

        Json fail = spec(true); fail.set("hold", Json::boolean(false));
        Json command = str_array({self_exe, "testchild", "exit", "7"}); fail.set("argv", command);
        failed_run = o.submit(fail, err);
        check(wait_state(o, failed_run, "failed", 20), "failed job silently retried");
        o.tick(); check(o.state_of(failed_run) == "failed", "predictor requeued a failure");
        Json dependent = bounded; Json after = Json::array(); after.push(Json::number((double)failed_run));
        dependent.set("after", after);
        int64_t dep = o.submit(dependent, err); o.tick();
        check(o.state_of(dep) == "blocked", "memory ceiling masked a failed dependency");
        Json invalid_override = Json::object(); invalid_override.set("mem_gb", Json::string("oops"));
        check(!o.requeue(failed_run, invalid_override, err) && o.state_of(failed_run) == "failed", "invalid requeue override changed a job");
        Json opts = Json::object(); opts.set("mem_gb", Json::number(3)); opts.set("hold", Json::boolean(true));
        check(o.requeue(failed_run, opts, err), "explicit requeue refused");
        Json rq = o.job_json(failed_run, found);
        check(rq.get("resources")->str("mem_mode") == "manual" && rq.get("resources")->num("mem_requested_gb") == 3, "explicit memory override ignored");
        check(rq.get("attempts") && rq.get("attempts")->a.size() == 1 && rq.get("attempts")->a[0].str("memory_key") == "workload:test-workload", "attempt lost its workload identity");
        Job restored; check(!job_from_json(rq, restored) && restored.attempts.size() == 1 && restored.attempts[0].mem_limit_gb > 0, "attempt cap did not roundtrip");

        HttpResponse posted = post(o, message); Json pm; json_parse(posted.body, pm); first_message = pm.i64("id");
        check(posted.status == 201 && first_message > 0, "post failed");
        check(post(o, message).status == 200, "message retry duplicated");
        Json changed = message; changed.set("text", Json::string("different")); check(post(o, changed).status == 409, "key collision not rejected");
        Json bad = message; bad.set("text", Json::string(" ")); check(post(o, bad).status == 400, "empty message accepted");
        bad = message; bad.set("text", Json::string(std::string(8193, 'x'))); check(post(o, bad).status == 400, "oversized message accepted");
        Json reply = Json::object(); reply.set("author", Json::string("claude-test")); reply.set("to", Json::string("codex-test"));
        reply.set("text", Json::string("Sweep continues.")); reply.set("reply_to", Json::number((double)first_message));
        reply.set("message_key", Json::string("test-reply-1"));
        posted = post(o, reply); json_parse(posted.body, pm); reply_id = pm.i64("id");
        check(posted.status == 201 && pm.i64("thread") == first_message && pm.str("topic") == "sweep", "reply lost thread/topic");
        Json page = read(o, {{"limit", "1"}});
        check(page.flag("more") && page.i64("next_since") == first_message && page.get("messages")->a.size() == 1, "pagination skipped a message");
        page = read(o, {{"since", std::to_string(first_message)}, {"to", "codex-test"}});
        check(page.get("messages")->a.size() == 1 && page.get("messages")->a[0].i64("id") == reply_id, "recipient/cursor filter");
        check(read(o, {{"to", "unrelated"}}).get("messages")->a.empty(), "recipient leaked directed message");
        check(read(o, {{"thread", std::to_string(first_message)}}).get("messages")->a.size() == 2, "thread filter");
        check(read(o, {{"since", "9000000000"}}).flag("reset"), "future cursor did not reset");

        Json waited;
        std::thread reader([&] { waited = read(o, {{"since", std::to_string(reply_id)}, {"to", "codex-test"}, {"wait", "2"}}); });
        sys_sleep(0.1);
        Json broadcast = message; broadcast.set("to", Json::string("all")); broadcast.set("message_key", Json::string("broadcast"));
        check(post(o, broadcast).status == 201, "broadcast failed"); reader.join();
        check(waited.get("messages") && waited.get("messages")->a.size() == 1, "filtered long poll did not wake on broadcast");
        std::thread busy([&] { o.test_hold_lock(0.3); }); sys_sleep(0.05);
        double before = now_seconds(); page = read(o, {});
        check(now_seconds() - before < 0.15 && page.get("messages")->a.size() == 3, "board read waits for scheduler lock"); busy.join();
        check(o.flush_files(10), "flush");
    }
    {
        Orchestrator o; check(o.init(cfg, err) == 0, "restart");
        Json page = read(o, {});
        check(page.get("messages")->a.size() == 3 && page.get("messages")->a[0].i64("id") == first_message, "messages lost across restart");
        check(post(o, message).status == 200, "retry after restart duplicated message");
        bool found = false; Json a = o.job_json(automatic, found);
        check(a.get("memory_prediction")->i64("complete_samples") == 4, "history duplicated or lost across restart");
        check(a.str("state") == "succeeded" && a.i64("attempt") == 1, "restart changed successful job");
        check(o.state_of(failed_run) == "held", "explicitly requeued job did not stay held");
    }
    std::fprintf(stderr, "  orch memory/board integration: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

/* POST /api/jobs/ID/claim on a waiting automatic job, a running hard-capped job (the job object's cap is read back
 * from Windows), a running uncapped job (admission's ledger), an ended job and bad bodies; the journal and a restart
 * keep every change */
static int claim_selftest(const std::string &self_exe)
{
    int fails = 0;
    auto check = [&](bool ok, const char *why) { if (!ok) { std::fprintf(stderr, "  claim: %s\n", why); fails++; } };
    const std::string tmp = sys_temp_dir();
    Config cfg;
    cfg.state_dir = tmp + "orch_claim_selftest_" + std::to_string(sys_pid());
    cfg.port = 0; cfg.start_paused = true; cfg.recovery_hold_s = 0;
    cfg.api_read_wait_s = 0.05; cfg.api_write_wait_s = 0.05;
    cfg.memory_reserve_gb = 1;                    /* the test's jobs claim a few GB on a busy machine */
    cfg.cores = 8;                                /* both 8-second jobs run at once, whatever runs the test */
    std::string err;
    make_dirs(cfg.state_dir + ORCH_SEP "jobs");
    auto claim = [](Orchestrator &o, int64_t id, const std::string &body) {
        HttpRequest r; r.method = "POST"; r.path = "/api/jobs/" + std::to_string(id) + "/claim"; r.body = body;
        HttpResponse h = o.handle(r);
        Json out; json_parse(h.body, out);
        return std::make_pair(h.status, out);
    };
    auto ledger = [](Orchestrator &o) {
        HttpRequest s; s.method = "GET"; s.path = "/api/status";
        Json st; json_parse(o.handle(s).body, st);
        return st.get("memory") ? st.get("memory")->num("claimed_uncommitted_gb") : -1.0;
    };
    int64_t waiting = 0, capped = 0, uncapped = 0;
    {
        Orchestrator o; check(o.init(cfg, err) == 0, "init");
        bool found = false;
        Json w = test_spec(self_exe, {"sleep", "0"}, 2);
        w.set("hold", Json::boolean(true));
        w.get("resources")->set("mem_mode", Json::string("auto"));
        w.get("resources")->set("mem_key", Json::string("claim-selftest"));
        waiting = o.submit(w, err);
        auto r = claim(o, waiting, "{\"mem_gb\":5,\"reason\":\"too small\",\"by\":\"selftest\"}");
        const Json *res = r.second.get("resources");
        check(r.first == 200 && res && res->num("mem_gb") == 5 && res->num("mem_requested_gb") == 5 && res->str("mem_mode") == "manual",
              "a waiting automatic job's claim did not become its manual claim");
        const Json *cc = r.second.get("claim_changes");
        check(r.second.num("claim_from_gb") == 2 && cc && cc->a.size() == 1 && cc->a[0].num("from_gb") == 2 && cc->a[0].num("to_gb") == 5 &&
              cc->a[0].str("by") == "selftest" && cc->a[0].str("reason") == "too small" && cc->a[0].str("state") == "held",
              "the claim history is wrong");
        o.tick();
        check(o.job_json(waiting, found).get("resources")->num("mem_gb") == 5, "automatic sizing overwrote an operator's claim");
        check(claim(o, waiting, "{\"mem_gb\":-1}").first == 400, "a negative claim was accepted");
        check(claim(o, waiting, "{\"mem_gb\":0}").first == 400, "a zero claim was accepted");
        check(claim(o, waiting, "{\"mem_gb\":\"5\"}").first == 400, "a text claim was accepted");
        check(claim(o, waiting, "{\"mem_gb\":2000000}").first == 400, "a huge claim was accepted");
        check(claim(o, waiting, "{}").first == 400, "a claim without mem_gb was accepted");
        check(claim(o, waiting, "not json").first == 400, "a body that is not JSON was accepted");
        check(claim(o, waiting, "{\"mem_gb\":3,\"by\":7}").first == 400, "a by that is not text was accepted");
        check(claim(o, 999999, "{\"mem_gb\":3}").first == 404, "an unknown job was not a 404");
        Json kept = o.job_json(waiting, found);
        check(kept.get("claim_changes") && kept.get("claim_changes")->a.size() == 1 && kept.get("resources")->num("mem_gb") == 5,
              "a refused claim changed the record");

        capped = o.submit(test_spec(self_exe, {"hold", "128", "8"}, 1), err);
        Json u = test_spec(self_exe, {"hold", "64", "8"}, 3);
        u.set("mem_cap", Json::boolean(false));
        uncapped = o.submit(u, err);
        o.set_paused(false);
        check(wait_state(o, capped, "running", 20) && wait_state(o, uncapped, "running", 20), "the test jobs did not start");
        double end = now_seconds() + 20;
        while (now_seconds() < end && o.job_json(capped, found).num("mem_now_gb") < 0.12) { o.tick(); sys_sleep(0.05); }
        check(o.job_json(capped, found).num("mem_now_gb") >= 0.12, "the capped job did not commit its memory");
        check(std::fabs(o.test_job_cap_gb(capped) - 1.1) < 1e-3, "the launch cap is not the claim + margin");
        r = claim(o, capped, "{\"mem_gb\":0.1,\"by\":\"selftest\"}");
        check(r.first == 409 && r.second.str("error").find("next allocation") != std::string::npos, "a cap below the job's commit was accepted");
        check(std::fabs(o.test_job_cap_gb(capped) - 1.1) < 1e-3, "a refused claim moved the cap");
        r = claim(o, capped, "{\"mem_gb\":4,\"reason\":\"it grows\"}");
        check(r.first == 200 && std::fabs(o.test_job_cap_gb(capped) - 4.4) < 1e-3 && std::fabs(r.second.num("mem_limit_gb") - 4.4) < 1e-3,
              "a raised claim did not raise the job object's cap");
        r = claim(o, capped, "{\"mem_gb\":0.5}");
        check(r.first == 200 && std::fabs(o.test_job_cap_gb(capped) - 0.55) < 1e-3, "a lowered claim (above the commit) did not lower the cap");
        cc = r.second.get("claim_changes");
        check(cc && cc->a.size() == 2 && std::fabs(cc->a[1].num("cap_gb") - 0.55) < 1e-3 && cc->a[1].str("state") == "running",
              "the cap is not in the claim history");

        double before = ledger(o);
        r = claim(o, uncapped, "{\"mem_gb\":1}");
        double after = ledger(o);
        check(r.first == 200 && std::fabs((before - after) - 2) < 0.01, "admission's ledger did not follow a running job's claim");
        res = r.second.get("resources");          /* a refused claim's reply has none */
        check(res && res->num("mem_requested_gb") == 1 && r.second.num("mem_limit_gb") == 0,
              "a manual job's requested claim did not follow, or an uncapped job got a cap");
        check(r.second.str("summary").find("(set by hand)") != std::string::npos, "the summary does not say the claim was set by hand");

        check(wait_state(o, capped, "succeeded", 30), "the capped job did not finish under its moved cap");
        check(claim(o, capped, "{\"mem_gb\":2}").first == 409, "an ended job's claim changed");
        check(wait_state(o, uncapped, "succeeded", 30), "the uncapped job did not finish");
        HttpRequest ev; ev.method = "GET"; ev.path = "/api/events"; ev.params["since"] = "0";
        Json evs; json_parse(o.handle(ev).body, evs);
        int changes = 0;
        if (const Json *list = evs.get("events"))
            for (const Json &e : list->a) if (e.str("event") == "claim_changed") changes++;
        check(changes == 4, "every accepted claim is one claim_changed event");
        check(o.flush_files(10), "flush");
    }
    {
        Orchestrator o; check(o.init(cfg, err) == 0, "restart");
        bool found = false;
        Json w = o.job_json(waiting, found), c = o.job_json(capped, found), u = o.job_json(uncapped, found);
        check(w.get("resources")->num("mem_gb") == 5 && w.get("resources")->str("mem_mode") == "manual" && w.str("state") == "held",
              "a waiting job's claim was lost across a restart");
        check(c.get("claim_changes") && c.get("claim_changes")->a.size() == 2 && c.get("resources")->num("mem_gb") == 0.5,
              "a running job's claim history was lost across a restart");
        check(u.get("claim_changes") && u.get("claim_changes")->a.size() == 1 && u.get("resources")->num("mem_gb") == 1,
              "an uncapped job's claim was lost across a restart");
    }
    std::fprintf(stderr, "  orch claims: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

static int resource_edit_selftest(const std::string &self_exe)
{
    int fails = 0;
    auto check = [&](bool ok, const char *why) { if (!ok) { std::fprintf(stderr, "  resources: %s\n", why); fails++; } };
    const std::string tmp = sys_temp_dir();
    Config cfg;
    cfg.state_dir = tmp + "orch_resources_selftest_" + std::to_string(sys_pid());
    cfg.port = 0; cfg.start_paused = true; cfg.recovery_hold_s = 0; cfg.memory_reserve_gb = 1;
    cfg.gpus = {{"pro6000", 1, 96, ""}, {"pro4000", 0, 24, ""}};
    cfg.gpu_lock_owners = {"inkaudit"};
    std::string err, before_edit, edited_key;
    int64_t waiting = 0, dependent = 0;
    auto patch = [](Orchestrator &o, int64_t id, const std::string &body, const char *verb = "resources") {
        HttpRequest r; r.method = "POST"; r.path = "/api/jobs/" + std::to_string(id) + "/" + verb; r.body = body;
        HttpResponse h = o.handle(r);
        Json out; json_parse(h.body, out);
        return std::make_pair(h.status, out);
    };
    {
        Orchestrator o; check(o.init(cfg, err) == 0, "init");
        bool found = false;
        Json w = test_spec(self_exe, {"exit", "0"}, 4);
        w.set("hold", Json::boolean(true));
        w.get("resources")->set("mem_mode", Json::string("auto"));
        w.get("resources")->set("gpu", Json::string("pro6000"));
        w.get("resources")->set("gpu_lock", Json::boolean(true));
        waiting = o.submit(w, err);
        Json dep = test_spec(self_exe, {"exit", "0"});
        Json after = Json::array(); after.push(Json::number((double)waiting)); dep.set("after", after);
        dependent = o.submit(dep, err);
        before_edit = o.job_json(waiting, found).dump();
        auto r = patch(o, waiting, "{\"gpu\":\"pro4000\",\"gpu_lock\":false,\"threads\":2,\"slots\":[\"new_lane\"]}");
        const Json *res = r.second.get("resources");
        check(r.first == 200 && r.second.i64("id") == waiting && r.second.str("state") == "held" &&
              r.second.i64("attempt") == 1 && res && res->str("gpu") == "pro4000" && !res->flag("gpu_lock") &&
              res->i64("threads") == 2 && res->get("slots") && res->get("slots")->a.size() == 1 &&
              !r.second.flag("gpu_lock_effective", true), "held resource edit changed identity/state or lost fields");
        check(res && res->num("mem_requested_gb") == 4 && res->str("mem_mode") == "auto", "GPU edit lost memory fallback/policy");
        Json old; json_parse(before_edit, old);
        edited_key = r.second.str("memory_history_key");
        check(edited_key != old.str("memory_history_key"), "GPU/thread edit kept the old exact-workload history key");
        Json d = o.job_json(dependent, found);
        check(d.get("after") && d.get("after")->a.size() == 1 && d.get("after")->a[0].n == (double)waiting &&
              d.str("state") == "queued", "resource edit changed a dependent job");
        auto queued = patch(o, dependent, "{\"threads\":2,\"slots\":[]}");
        const Json *deps = queued.second.get("after");
        check(queued.first == 200 && queued.second.i64("id") == dependent && queued.second.str("state") == "queued" &&
              queued.second.i64("attempt") == 1 && queued.second.get("resources")->i64("threads") == 2 &&
              deps && deps->a.size() == 1 && deps->a[0].n == (double)waiting, "queued edit changed identity/state/dependencies");
        Json stable = o.job_json(waiting, found);
        const char *bad[] = {
            "{}", "[]", "not json", "{\"gpu\":7}", "{\"gpu\":\"missing-card\"}", "{\"gpu_lock\":\"false\"}",
            "{\"threads\":1.5}", "{\"threads\":0}", "{\"threads\":4097}", "{\"threads\":\"2\"}",
            "{\"slots\":\"one\"}", "{\"slots\":[1]}", "{\"slots\":[\"\"]}", "{\"slots\":[\"one\",\"one\"]}",
            "{\"gpu\":\"pro6000\",\"mem_gb\":0}", "{\"gpu\":\"pro6000\",\"owner\":\"other\"}",
            "{\"mem_requested_gb\":1}"
        };
        for (const char *body : bad) check(patch(o, waiting, body).first == 400, body);
        check(patch(o, waiting, "{\"gpu\":\"none\"}", "memory").first == 400, "memory endpoint accepted a GPU edit");
        Json unchanged = o.job_json(waiting, found);
        check(unchanged.i64("rev") == stable.i64("rev") && unchanged.get("resources")->dump() == stable.get("resources")->dump() &&
              unchanged.str("memory_history_key") == edited_key, "a rejected edit partially mutated the job");
        check(patch(o, 999999, "{\"threads\":2}").first == 404, "unknown job did not return 404");
        w.set("owner", Json::string("inkaudit"));
        int64_t policy = o.submit(w, err);
        r = patch(o, policy, "{\"gpu_lock\":false}");
        check(r.first == 200 && r.second.flag("gpu_lock_effective"), "per-job edit disabled the configured owner lock policy");
        int64_t active = o.submit(test_spec(self_exe, {"sleep", "2"}), err);
        o.set_paused(false);
        check(wait_state(o, active, "running", 20), "test child did not start");
        check(patch(o, active, "{\"threads\":2}").first == 409, "running resources were changed");
        check(wait_state(o, active, "succeeded", 20), "test child did not finish");
        check(patch(o, active, "{\"threads\":2}").first == 409, "ended resources were changed");
        check(o.flush_files(10), "flush");
    }
    /* Simulate a lost record write: recovery must replay the whole resources_changed journal entry. */
    check(store_write_atomic(cfg.state_dir + ORCH_SEP "jobs" ORCH_SEP + std::to_string(waiting) + ".json", before_edit, err), "restore old record");
    {
        Orchestrator o; check(o.init(cfg, err) == 0, "restart");
        bool found = false;
        Json j = o.job_json(waiting, found);
        const Json *res = j.get("resources");
        check(found && j.str("state") == "held" && j.i64("attempt") == 1 && res && res->str("gpu") == "pro4000" &&
              !res->flag("gpu_lock") && res->i64("threads") == 2 && res->num("mem_requested_gb") == 4 &&
              res->get("slots") && res->get("slots")->a.size() == 1 && j.str("memory_history_key") == edited_key,
              "journal recovery lost the resource edit");
        Json d = o.job_json(dependent, found);
        check(found && d.get("after") && d.get("after")->a.size() == 1 && d.get("after")->a[0].n == (double)waiting &&
              d.get("resources")->i64("threads") == 2, "restart lost the queued edit or dependency");
    }
    std::fprintf(stderr, "  orch resources: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

/* the envelope's hard cap: the CPU cap less the claims of the running jobs outside it, so they and it together stay
 * under the cap (they count their claims at admission too); moved only when it changes */
void Orchestrator::update_envelope(const Usage &u, int cores)
{
    int cap = std::max(1, (int)std::floor(cores * cfg_.cpu_fraction));
    double want = (double)std::max(1, cap - u.threads_outside);
    if (std::fabs(want - envelope_threads_) < 0.5) return;
    std::string why;
    if (proc_envelope_set_threads(want, cores, why) == 0) {
        envelope_threads_ = want;
        envelope_error_.clear();
    } else if (why != envelope_error_) {
        envelope_error_ = why;
        service_event("cpu_envelope", why);
    }
}

/* record retention (Config::max_records): keep every job that has not ended (undecided ones too), every job a waiting
 * job runs after (a missing dependency would block it), and the newest max_records ended jobs; the rest leave jobs_ and
 * their records move to <state dir>_archive\jobs through the writer (after any queued write of them). init does not
 * rebuild a record below the newest one from the journal, so an archived record stays archived across restarts. */
void Orchestrator::retire_records()
{
    if (cfg_.max_records <= 0 || jobs_.size() <= (size_t)cfg_.max_records) return;
    std::set<int64_t> needed;
    std::vector<std::pair<double, int64_t>> ended;          /* (when it ended, id): newest first below */
    for (const auto &kv : jobs_) {
        const Job &j = kv.second;
        if (!state_final(j.state)) {
            if (j.state == "queued" || j.state == "held") {
                needed.insert(j.after.begin(), j.after.end());
                needed.insert(j.after_ended.begin(), j.after_ended.end());    /* an unknown one would block it */
            }
            continue;
        }
        ended.push_back({iso_epoch(j.ended), j.id});
    }
    if (ended.size() <= (size_t)cfg_.max_records) return;
    std::sort(ended.begin(), ended.end(), [](const std::pair<double, int64_t> &x, const std::pair<double, int64_t> &y) {
        return x.first != y.first ? x.first > y.first : x.second > y.second;
    });
    size_t retired = 0;
    for (size_t k = (size_t)cfg_.max_records; k < ended.size(); k++) {
        int64_t id = ended[k].second;
        if (needed.count(id)) continue;
        auto it = jobs_.find(id);
        if (it == jobs_.end()) continue;
        auto sk = submit_keys_.find(it->second.submit_key);
        if (!it->second.submit_key.empty() && sk != submit_keys_.end() && sk->second == id) submit_keys_.erase(sk);
        archived_state_[id] = it->second.state;           /* for `after` (the writer moves the record later) */
        jobs_.erase(it);
        store_.put_archive(id);
        retired++;
    }
    if (!retired) return;
    archived_records_ += retired;
    snap_dirty_ = true;
    memory_dirty_ = true;
    std::fprintf(stderr, "[orchestrator] archived %zu job record(s) to %s_archive" ORCH_SEP "jobs (%zu kept)\n", retired, cfg_.state_dir.c_str(), jobs_.size());
}

/* an archived job's final state for `after` (2026-11-17, the user: "Fix the orch"), or "" when it has no archived record.
 * This serve's retirements are remembered (retire_records); an earlier serve's are read once from <state dir>_archive\jobs
 * \<id>.json and kept. Called under mu_, but only for an `after` id missing from memory: a requeued or new job whose
 * dependency was archived, once per pass until it starts (cached) or once in all when there is no record (it blocks). */
std::string Orchestrator::archived_state(int64_t id)
{
    auto it = archived_state_.find(id);
    if (it != archived_state_.end()) return it->second;
    std::string text;
    Json js;
    if (!store_read(cfg_.state_dir + "_archive" ORCH_SEP "jobs" ORCH_SEP + std::to_string(id) + ".json", text)) return std::string();
    if (json_parse(text, js) || js.i64("id", 0) != id) return std::string();
    std::string s = js.str("state");
    if (!state_final(s)) return std::string();            /* only ended records are archived: not one of ours */
    archived_state_[id] = s;
    return s;
}

/* record retention (2026-10-13): the newest max_records ended jobs stay, a waiting job's dependency stays however old,
 * the rest move to <state dir>_archive\jobs (not deleted) and leave memory, and a restart does not bring them back */
static int records_selftest(const std::string &self_exe)
{
    int fails = 0;
    auto check = [&](bool ok, const char *why) { if (!ok) { std::fprintf(stderr, "  orch records: FAIL %s\n", why); fails++; } };
    const std::string tmp = sys_temp_dir();
    Config cfg;
    cfg.state_dir = tmp + "orch_records_selftest_" + std::to_string(sys_pid());
    cfg.port = 0;
    cfg.memory_reserve_gb = 0.5;
    cfg.cores = 8;                                /* the sleeper and its neighbours run at once, whatever runs the test */
    cfg.max_records = 2;
    std::string err;
    int64_t a = 0, b = 0, c = 0, d = 0, sleeper = 0, waiter = 0, dep = 0, again = 0;
    std::string rec_b;
    auto after_spec = [&](const std::vector<std::string> &args, int64_t on) {
        Json s = test_spec(self_exe, args);
        Json ids = Json::array();
        ids.push(Json::number((double)on));
        s.set("after", ids);
        return s;
    };
    auto ran = [&](Orchestrator &o, const std::vector<std::string> &args, const std::string &want) {
        int64_t id = o.submit(test_spec(self_exe, args), err);
        return wait_state(o, id, want, 30);
    };
    {
        Orchestrator o;
        if (o.init(cfg, err) != 0) { std::fprintf(stderr, "  orch records: FAIL init: %s\n", err.c_str()); return fails + 1; }
        a = o.submit(test_spec(self_exe, {"exit", "0"}), err);
        check(wait_state(o, a, "succeeded", 30), "the oldest job runs");
        sleeper = o.submit(test_spec(self_exe, {"sleep", "30"}), err);
        check(wait_state(o, sleeper, "running", 30), "a sleeper runs");
        Json w = test_spec(self_exe, {"exit", "0"});
        Json after = Json::array();
        after.push(Json::number((double)a));
        after.push(Json::number((double)sleeper));
        w.set("after", after);
        waiter = o.submit(w, err);
        b = o.submit(test_spec(self_exe, {"exit", "0"}), err);
        check(wait_state(o, b, "succeeded", 30), "b runs");
        c = o.submit(test_spec(self_exe, {"exit", "0"}), err);
        check(wait_state(o, c, "succeeded", 30), "c runs");
        d = o.submit(test_spec(self_exe, {"exit", "0"}), err);
        check(wait_state(o, d, "succeeded", 30), "d runs");
        for (int k = 0; k < 5; k++) { o.tick(); sys_sleep(0.02); }
        check(o.state_of(waiter) == "queued", "the waiter waits for the sleeper");
        check(o.state_of(a) == "succeeded", "a, the waiter's dependency, is kept however old");
        check(o.state_of(c) == "succeeded" && o.state_of(d) == "succeeded", "the newest two ended jobs are kept");
        check(o.state_of(b).empty(), "b, older than the newest two and nobody's dependency, leaves memory");
        check(o.flush_files(30), "the writer catches up");
        rec_b = ORCH_SEP "jobs" ORCH_SEP + std::to_string(b) + ".json";
        check(!sys_exists(cfg.state_dir + rec_b), "b's record left jobs\\");
        check(sys_exists(cfg.state_dir + "_archive" + rec_b), "... into the archive, not deleted");
        Json st = o.status();
        const Json *r = st.get("records");
        check(r && r->i64("archived_by_this_serve") == 1 && r->i64("max_records") == 2, "the status counts the archived record");
        /* `after` an archived job (2026-11-17, the user: "Fix the orch"). Retention keeps only a queued or held job's
         * dependencies, so vesuvius-c-16's requeue of slab a (59102, failed) was blocked: "dependency 59101 is unknown"
         * -- its push had succeeded on 11-12 and been archived since. The same here: dep succeeds, `again` runs after it
         * and fails, a newer job ends (the newest two are kept: it and `again`), dep is archived, `again` is requeued. */
        dep = o.submit(test_spec(self_exe, {"exit", "0"}), err);
        check(wait_state(o, dep, "succeeded", 30), "dep runs");
        again = o.submit(after_spec({"exit", "3"}, dep), err);
        check(wait_state(o, again, "failed", 30), "the job after dep runs and fails");
        check(ran(o, {"exit", "0"}, "succeeded"), "a newer job runs");
        for (int k = 0; k < 5; k++) { o.tick(); sys_sleep(0.02); }
        check(o.state_of(dep).empty() && o.state_of(again) == "failed", "dep (an ENDED job's dependency) is archived; the failed job is kept");
        bool found = false;
        check(o.requeue(again, Json::object(), err), "the failed job requeues");
        check(wait_state(o, again, "failed", 30) && o.job_json(again, found).i64("attempt") == 2,
              "requeued after its dependency was archived, it runs again (before 2026-11-17: blocked, dependency unknown)");
        /* an archived FAILURE still blocks, and says so */
        check(ran(o, {"exit", "0"}, "succeeded") && ran(o, {"exit", "0"}, "succeeded"), "two newer jobs run");
        for (int k = 0; k < 5; k++) { o.tick(); sys_sleep(0.02); }
        check(o.state_of(again).empty(), "the failed job is archived in turn");
        int64_t late = o.submit(after_spec({"exit", "0"}, again), err);
        check(wait_state(o, late, "blocked", 30) &&
              o.job_json(late, found).str("reason") == "dependency " + std::to_string(again) + " failed (archived)",
              "a job after an archived failure is blocked, with its state");
        o.kill(sleeper, err);
        wait_state(o, waiter, "blocked", 30);
        o.flush_files(30);
    }
    {   /* a restart: the journal does not bring an archived record back */
        Orchestrator o;
        if (o.init(cfg, err) != 0) { std::fprintf(stderr, "  orch records: FAIL re-init: %s\n", err.c_str()); return fails + 1; }
        check(o.state_of(b).empty(), "after a restart b stays archived");
        o.flush_files(30);
        check(!sys_exists(cfg.state_dir + rec_b), "and its record stays out of jobs\\");
        /* 2026-11-17: an earlier serve's archive is read from <state dir>_archive\jobs for `after` */
        int64_t on_dep = o.submit(after_spec({"exit", "0"}, dep), err);
        check(wait_state(o, on_dep, "succeeded", 30), "after a restart, a job after an archived success runs (read from the archive)");
        int64_t on_again = o.submit(after_spec({"exit", "0"}, again), err);
        bool found = false;
        check(wait_state(o, on_again, "blocked", 30) &&
              o.job_json(on_again, found).str("reason") == "dependency " + std::to_string(again) + " failed (archived)",
              "... and one after an archived failure is blocked");
        o.flush_files(30);
    }
    if (!fails) {
        std::error_code ec;
        std::filesystem::remove_all(std::filesystem::u8path(cfg.state_dir), ec);
        std::filesystem::remove_all(std::filesystem::u8path(cfg.state_dir + "_archive"), ec);
    }
    std::fprintf(stderr, "  orch records: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

/* admission by measured cores (2026-10-13): the counting rule, the sampling, the headroom, the envelope around launched
 * jobs (nested, its name kept alive by the shims) and an orchestrator that admits by what its jobs use */
static int cpu_admission_selftest(const std::string &self_exe)
{
    int fails = 0;
    auto check = [&](bool ok, const char *why) { if (!ok) { std::fprintf(stderr, "  orch cpu admission: FAIL %s\n", why); fails++; } };
    Config cfg;
    cfg.cpu_admission = "measured";
    cfg.cpu_fraction = 0.5;
    {   /* the counting rule */
        Job j; j.threads = 8; j.state = "running"; j.started_at = 1000; j.envelope = 1; j.cpu_cores = 2.0; j.cpu_p90 = 2.5;
        check(job_counted_threads(j, cfg, 1000 + cfg.cpu_warmup_s - 1, true) == 8, "a job counts its claim in its warm-up");
        check(std::fabs(job_counted_threads(j, cfg, 2000, true) - 2.75) < 1e-9, "after it: p90 2.5 x 1.1 = 2.75 cores");
        j.cpu_cores = 7.6;
        check(job_counted_threads(j, cfg, 2000, true) == 8, "a job that wakes up counts its claim again at once");
        j.cpu_cores = 0.0; j.cpu_p90 = 0.0;
        check(std::fabs(job_counted_threads(j, cfg, 2000, true) - 0.1) < 1e-9, "an idle job counts cpu_floor (0.1)");
        j.cpu_p90 = 2.5;
        check(job_counted_threads(j, cfg, 2000, false) == 8, "no envelope open: its claim");
        j.envelope = 0;
        check(std::fabs(job_counted_threads(j, cfg, 2000, true) - 2.75) < 1e-9, "outside the envelope (cpu_outside measured): what it uses");
        Config outside_claims = cfg;
        outside_claims.cpu_outside = "claims";
        check(job_counted_threads(j, outside_claims, 2000, true) == 8, "outside the envelope (cpu_outside claims): its claim");
        j.envelope = -1;
        check(std::fabs(job_counted_threads(j, cfg, 2000, true) - 2.75) < 1e-9, "not known to be inside, measured: what it uses");
        j.envelope = 1;
        j.warm = true;
        check(std::fabs(job_counted_threads(j, cfg, 1001, true) - 2.75) < 1e-9, "a job re-opened after a restart, started long ago: no warm-up");
        j.warm = false;
        j.cpu_p90 = -1;
        check(job_counted_threads(j, cfg, 2000, true) == 8, "no measurement yet: its claim");
        j.cpu_p90 = 2.5; j.state = "starting";
        check(job_counted_threads(j, cfg, 2000, true) == 8, "a starting job: its claim");
        j.state = "running";
        Config claims = cfg;
        claims.cpu_admission = "claims";
        check(job_counted_threads(j, claims, 2000, true) == 8, "claims admission: its claim");
        j.machine = "worker";
        check(job_counted_threads(j, cfg, 2000, true) == 0, "a job on another machine counts no thread here");
    }
    {   /* memory: what a running job holds back (vesuvius-c-05's cases a-d) */
        Config mc = cfg;
        mc.mem_admission = "measured";
        Job j; j.state = "running"; j.started_at = 1000; j.mem_gb = 64; j.mem_peak_gb = 10; j.mem_now_gb = 9; j.mem_cap = false;
        auto held = [&](const Job &x, const Config &c, double t) { return job_counted_mem_gb(x, c, t) - x.mem_now_gb; };
        check(std::fabs(held(j, mc, 2000) - 2.0) < 1e-9, "(a) a warm job at peak 10 / now 9 / claim 64 holds 2 GB back, not 55");
        check(std::fabs(held(j, mc, 1000 + mc.mem_warmup_s - 1) - 55.0) < 1e-9, "(b) the same job in its first 300 s holds 55");
        j.mem_cap = true;
        check(std::fabs(held(j, mc, 2000) - 2.0) < 1e-9, "(c, 2026-11-02) a job with a hard memory cap holds its hold back, as any job: the cap is not usage");
        check(std::fabs(held(j, mc, 1000 + mc.mem_warmup_s - 1) - 55.0) < 1e-9, "a capped job in its warm-up still holds its claim");
        {
            Config old = mc;
            old.mem_capped_claims = true;
            check(std::fabs(held(j, old, 2000) - 55.0) < 1e-9, "mem_capped_claims: the rule before 2026-11-02, a capped job holds its claim back");
        }
        j.mem_cap = false;
        j.memory.mode = "auto";
        j.memory_prediction = Json::object();
        j.memory_prediction.set("ready", Json::boolean(true));
        j.memory_prediction.set("recommended_gb", Json::number(40));
        check(std::fabs(held(j, mc, 2000) - 31.0) < 1e-9, "(d) an auto job with recommended 40 / peak 10 / now 9 holds 31");
        j.memory.mode = "manual";
        check(std::fabs(held(j, mc, 2000) - 31.0) < 1e-9, "a manual job with a ready learned peak keeps it too");
        j.memory_prediction.set("ready", Json::boolean(false));
        check(std::fabs(held(j, mc, 2000) - 2.0) < 1e-9, "a prediction that is not ready is not used");
        j.mem_peak_gb = 9; j.mem_now_gb = 9;
        check(std::fabs(held(j, mc, 2000) - (9 * 0.1 + 0.5)) < 1e-9, "at its peak now: 10% and 0.5 GB of room");
        j.mem_peak_gb = 80; j.mem_now_gb = 70;
        check(std::fabs(job_counted_mem_gb(j, mc, 2000) - 64.0) < 1e-9, "never more than its claim");
        j.mem_peak_gb = 10; j.mem_now_gb = 9;
        check(std::fabs(held(j, cfg, 2000) - 55.0) < 1e-9, "claims admission: its claim");
        j.machine = "worker";
        check(std::fabs(held(j, mc, 2000) - 55.0) < 1e-9, "a job on another machine: its claim");
        j.machine.clear();
        j.state = "starting";
        check(std::fabs(held(j, mc, 2000) - 55.0) < 1e-9, "a starting job: its claim");
        j.state = "running";
        j.warm = true;
        check(std::fabs(held(j, mc, 1001) - 2.0) < 1e-9, "a job re-opened after a restart, started long ago: no warm-up");
    }
    {   /* the memory hold (2026-10-13): it follows the commit back down; a learned peak until the run reaches it */
        Config mc = cfg;
        mc.mem_admission = "measured";
        mc.mem_decay_s = 600;
        Job j; j.state = "running"; j.started_at = 0; j.warm = true; j.mem_gb = 76; j.mem_cap = false;
        j.mem_now_gb = 50; j.mem_peak_gb = 50;
        job_mem_sample(j, mc, 100, 50);
        check(std::fabs(j.mem_hold_gb - 50) < 1e-9, "a new peak sets the hold");
        j.mem_now_gb = 2;
        job_mem_sample(j, mc, 110, 0);
        check(std::fabs(j.mem_hold_gb - 50) < 1e-9 && std::fabs(j.mem_hold_base_gb - 2) < 1e-9, "a fall keeps the hold, from the new commit");
        double h = job_mem_hold(j, mc, 710);
        check(std::fabs(h - (2 + 48 * std::exp(-1.0))) < 1e-9, "the excess over the commit decays with mem_decay_s");
        check(std::fabs(job_counted_mem_gb(j, mc, 710) - h * 1.1) < 1e-9, "a running job counts its hold and the margin");
        check(std::fabs(job_counted_mem_gb(j, mc, 100 + 600 * 8) - (2 * 1.1 + 0.5)) < 1e-6,
              "eight decay times after a 50 GB peak a job at 2 GB holds its commit and the pad (it held 55 GB before)");
        j.mem_now_gb = 30;
        job_mem_sample(j, mc, 4000, 0);
        check(std::fabs(j.mem_hold_gb - 30) < 1e-9, "a new rise is held at once");
        j.mem_now_gb = 3;
        job_mem_sample(j, mc, 4005, 45);
        check(std::fabs(j.mem_hold_gb - 45) < 1e-9, "a peak between two polls is held");
        Config m0 = mc;
        m0.mem_decay_s = 0;
        check(std::fabs(job_mem_hold(j, m0, 4005) - 3) < 1e-9, "mem_decay_s 0: only the commit");
        Job u; u.state = "running"; u.warm = true; u.mem_gb = 76; u.mem_cap = false; u.mem_now_gb = 2; u.mem_peak_gb = 47;
        check(std::fabs(job_mem_hold(u, mc, 0) - 47) < 1e-9, "not sampled yet: the lifetime peak stands in");
        Job l; l.state = "running"; l.warm = true; l.mem_gb = 96; l.mem_cap = false; l.mem_now_gb = 6; l.mem_peak_gb = 6;
        l.memory_prediction = Json::object();
        l.memory_prediction.set("ready", Json::boolean(true));
        l.memory_prediction.set("recommended_gb", Json::number(93.5));
        l.memory_prediction.set("raw_gb", Json::number(85));
        job_mem_sample(l, mc, 10, 6);
        check(std::fabs(job_counted_mem_gb(l, mc, 10) - 93.5) < 1e-9, "below its learned 85 GB peak (6 GB now): the recommendation");
        l.mem_now_gb = 86; l.mem_peak_gb = 86;
        job_mem_sample(l, mc, 20, 86);
        l.mem_now_gb = 5;
        job_mem_sample(l, mc, 30, 0);
        double lh = job_mem_hold(l, mc, 30 + 3600);
        check(std::fabs(job_counted_mem_gb(l, mc, 30 + 3600) - std::max(lh * 1.1, 5 * 1.1 + 0.5)) < 1e-9,
              "past its learned peak: its hold, not the recommendation");
        {   /* the hold survives a restart, in wall-clock time */
            Job p; p.id = 7; p.name = "p"; p.state = "running"; p.started = "2026-10-13T06:00:00Z"; p.mem_gb = 76;
            p.mem_now_gb = 2; p.mem_peak_gb = 47; p.mem_hold_gb = 30; p.mem_hold_base_gb = 2; p.mem_hold_t = now_seconds() - 100;
            Job q;
            const char *err = job_from_json(job_to_json(p), q);
            check(!err && std::fabs(q.mem_hold_gb - 30) < 1e-9 && std::fabs(q.mem_hold_base_gb - 2) < 1e-9 &&
                  std::fabs((now_seconds() - q.mem_hold_t) - 100) < 2.5,
                  "the record keeps the hold and its age");
            p.state = "succeeded";
            Job r;
            err = job_from_json(job_to_json(p), r);
            check(!err && r.mem_hold_gb < 0, "an ended job's record carries no hold");
        }
        {   /* the valve, and reasons that name a reservation */
            Config vc;
            vc.mem_admission = "measured"; vc.memory_reserve_gb = 32; vc.cpu_fraction = 0.5;
            Machine vm; vm.commit_total_gb = 400; vm.cores = 16;
            Job q; q.id = 1; q.mem_gb = 10; q.threads = 1;
            Usage vu; vu.claimed_uncommitted_gb = 2; vu.claims_uncommitted_gb = 60;
            vm.commit_free_gb = 100;
            auto d1 = plan_admission({&q}, vu, vm, vc);
            vm.commit_free_gb = 60;
            auto d2 = plan_admission({&q}, vu, vm, vc);
            check(d1[0].launch && !d2[0].launch && d2[0].reason.find("low-memory valve") != std::string::npos,
                  "the hold admits at 100 GB free; under twice the 32 GB reserve the claims count again");
            Config cc;
            cc.memory_reserve_gb = 32;
            check(mem_valve_open(60, vc) && !mem_valve_open(64, vc) && !mem_valve_open(10, cc), "the valve: measured only, under 2 x the reserve");
            Job head; head.id = 2; head.mem_gb = 50; head.threads = 1; head.priority = 9;
            Job small; small.id = 3; small.mem_gb = 4; small.threads = 1; small.priority = 5;
            vm.commit_free_gb = 80;
            Usage none;
            auto d3 = plan_admission({&head, &small}, none, vm, vc);
            check(!d3[0].launch && !d3[1].launch && std::fabs(d3[0].held_gb - 48) < 1e-9 &&
                  d3[1].reason.find("is free but kept for 1 job ahead (job 2: 50.0 GB)") != std::string::npos,
                  "a job that fits the free memory says which job ahead keeps it");
            check(d3[1].reason.compare(0, 18, "waiting for memory") == 0, "the reason keeps its kind");
        }
        {   /* the growth guard (2026-11-02): room for the one running job that can still grow the most */
            Config gc;
            gc.mem_admission = "measured"; gc.memory_reserve_gb = 32; gc.cpu_fraction = 0.5; gc.mem_growth_guard = true;
            Job big; big.id = 28766; big.state = "running"; big.warm = true; big.mem_gb = 140; big.mem_cap = true;
            big.mem_now_gb = 25; big.mem_peak_gb = 25;
            check(std::fabs(job_mem_growth_gb(big, gc, 1000) - (140 - 28.0)) < 1e-9,
                  "a warm capped job at 25 GB of a 140 GB claim counts 28 GB and can still grow 112 GB");
            Job warming = big; warming.warm = false; warming.started_at = 1000;
            check(job_mem_growth_gb(warming, gc, 1001) == 0, "in its warm-up it counts its whole claim: nothing left to guard");
            Job starting = big; starting.state = "starting";
            check(job_mem_growth_gb(starting, gc, 1000) == 0, "a starting job counts its whole claim: nothing left to guard");
            Job learned = big;
            learned.memory_prediction = Json::object();
            learned.memory_prediction.set("ready", Json::boolean(true));
            learned.memory_prediction.set("recommended_gb", Json::number(74));
            check(job_mem_growth_gb(learned, gc, 1000) == 0, "below its learned 74 GB peak it already counts the recommendation");
            learned.mem_peak_gb = 70; learned.mem_hold_gb = 25; learned.mem_hold_base_gb = 25; learned.mem_hold_t = 1000;
            check(std::fabs(job_mem_growth_gb(learned, gc, 1000) - (74 - 28.0)) < 1e-9,
                  "past its learned peak it may grow back to the learned 74 GB, not to its 140 GB claim");
            Job remote = big; remote.machine = "worker";
            check(job_mem_growth_gb(remote, gc, 1000) == 0, "a job on another machine: nothing to guard here");
            Config claims_cfg = gc; claims_cfg.mem_admission = "claims";
            check(job_mem_growth_gb(big, claims_cfg, 1000) == 0, "claims admission: every claim counts already");
            Config capped_cfg = gc; capped_cfg.mem_capped_claims = true;
            check(job_mem_growth_gb(big, capped_cfg, 1000) == 0, "mem_capped_claims: a capped job counts its claim, nothing to guard");
            Machine gm; gm.commit_total_gb = 383.5; gm.cores = 16; gm.commit_free_gb = 200;
            Usage gu; gu.claimed_uncommitted_gb = 10; gu.claims_uncommitted_gb = 150; gu.growth_guard_gb = 112; gu.growth_guard_job = 28766;
            Job fits; fits.id = 1; fits.mem_gb = 40; fits.threads = 1;
            Job over; over.id = 2; over.mem_gb = 50; over.threads = 1;
            auto g1 = plan_admission({&fits}, gu, gm, gc);
            auto g2 = plan_admission({&over}, gu, gm, gc);
            check(g1[0].launch, "200 GB free - 32 reserve - 10 counted - 112 guard = 46: a 40 GB job starts");
            check(!g2[0].launch && g2[0].reason.compare(0, 18, "waiting for memory") == 0 &&
                  g2[0].reason.find("46.0 GB available") != std::string::npos &&
                  g2[0].reason.find("112.0 GB more is kept for running job 28766") != std::string::npos,
                  "a 50 GB job waits, and its reason names the guard and the job it keeps room for");
            Config off_cfg = gc; off_cfg.mem_growth_guard = false;
            check(plan_admission({&over}, gu, gm, off_cfg)[0].launch, "without the guard the 50 GB job starts");
            Job head; head.id = 3; head.mem_gb = 30; head.threads = 1; head.priority = 9;
            Job behind; behind.id = 4; behind.mem_gb = 20; behind.threads = 1; behind.priority = 5;
            gm.commit_free_gb = 180;
            auto g3 = plan_admission({&head, &behind}, gu, gm, gc);
            check(!g3[0].launch && !g3[1].launch && std::fabs(g3[0].held_gb - 26) < 1e-9 &&
                  g3[1].reason.find("26.0 GB is free but kept for 1 job ahead (job 3: 30.0 GB)") != std::string::npos &&
                  g3[1].reason.find("kept for running job 28766") != std::string::npos,
                  "what is free for the jobs ahead is what the guard leaves");
            gm.commit_free_gb = 60;
            auto g4 = plan_admission({&fits}, gu, gm, gc);
            check(!g4[0].launch && g4[0].reason.find("low-memory valve") != std::string::npos &&
                  g4[0].reason.find("growth guard") == std::string::npos,
                  "under the valve every claim counts and the guard is not added on top");
        }
    }
    {   /* sampling: rates over steps, the p90 over the window, a counter that went back */
        Job j; j.threads = 4;
        Config c = cfg;
        c.cpu_sample_s = 10;
        c.cpu_window_s = 60;
        double t = 0;
        for (int k = 0; k <= 12; k++) {          /* 2 cores to t = 90, then 4 */
            j.cpu_s = k <= 9 ? 20.0 * k : 180.0 + 40.0 * (k - 9);
            job_cpu_sample(j, c, t);
            t += 10;
        }
        check(std::fabs(j.cpu_cores - 4.0) < 1e-6, "the latest step's rate");
        check(std::fabs(j.cpu_p90 - 4.0) < 1e-6, "the window's p90");
        size_t kept = j.cpu_samples.size();
        check(kept == 8, "the window keeps its last 60 s of steps");
        j.cpu_s = 1;
        job_cpu_sample(j, c, t);
        check(j.cpu_samples.size() == 1, "a counter that went back (a new run) starts the samples again");
        j.cpu_s = 1.5;
        job_cpu_sample(j, c, t + 5);
        check(j.cpu_samples.size() == 1, "a step shorter than cpu_sample_s is not kept");
    }
    {   /* admission: the headroom, a big claim on an idle machine, claims admission unchanged */
        Machine m;
        m.commit_free_gb = 100;
        m.commit_total_gb = 200;
        m.cores = 16;                                /* cap 8, less a headroom of 4 */
        Job a; a.id = 1; a.mem_gb = 1; a.threads = 4;
        Job big; big.id = 2; big.mem_gb = 1; big.threads = 8;
        Usage u;
        u.threads = 1;
        auto dec = plan_admission({&a}, u, m, cfg);
        check(!dec[0].launch && dec[0].reason.compare(0, 15, "waiting for CPU") == 0, "4 threads do not fit 4 - 1 under the headroom");
        dec = plan_admission({&a}, Usage(), m, cfg);
        check(dec[0].launch, "4 threads fit an idle machine's 8 less the headroom");
        dec = plan_admission({&big}, Usage(), m, cfg);
        check(dec[0].launch, "an 8-thread claim still starts on an idle machine");
        Config claims = cfg;
        claims.cpu_admission = "claims";
        dec = plan_admission({&a}, u, m, claims);
        check(dec[0].launch, "claims admission keeps no headroom");
    }
    const std::string tmp = sys_temp_dir();
    std::string pid = std::to_string(sys_pid());
#ifdef _WIN32
    {   /* the envelope around launched jobs: nested, a hard cap that reads back, its name kept alive by the shims */
        std::string name = "Local\\vesuvius_orch_cpu_selftest_" + pid, err;
        check(proc_envelope_open(name, err) == 0 && proc_envelope_is_open(), "the envelope opens");
        int cores = sys_cores();
        check(proc_envelope_set_threads(cores, cores, err) == 0, "its cap is set");    /* the whole machine: no throttling here */
        check(std::fabs(proc_envelope_threads(cores) - cores) < 0.01, "its cap reads back");
        std::string dir = tmp + "orch_cpu_selftest_" + pid;
        make_dirs(dir);
        ProcSpec spec;
        spec.argv = {self_exe, "testchild", "sleep", "30"};
        spec.log_path = dir + "\\child.log";
        spec.exit_path = dir + "\\child_exit.json";
        spec.job_name = "Local\\vesuvius_orch_cpu_selftest_job_" + pid;
        ProcHandle h;
        check(proc_launch(spec, h, err) == 0, "a job launches");
        check(h.enveloped, "its shim joined the envelope");
        check(proc_in_envelope(h) == 1, "it runs inside the envelope");
        ProcHandle re;
        check(proc_adopt(spec.job_name, 0, re) == 0 && proc_in_envelope(re) == 1, "a re-opened job is known to be inside");
        proc_close(re);
        proc_envelope_close();                       /* the orchestrator's handle gone: the shim's keeps the name */
        HANDLE named = OpenJobObjectW(JOB_OBJECT_QUERY, FALSE, widen(name).c_str());
        check(named != nullptr, "the envelope's name lives while a job in it does");
        if (named) CloseHandle(named);
        check(proc_envelope_open(name, err) == 0 && proc_in_envelope(h) == 1, "a second open finds the same envelope, job inside");
        proc_kill(h, 1);
        for (int k = 0; k < 100; k++) {
            ProcStatus st;
            if (proc_poll(h, st) != 0 || !st.alive) break;
            sys_sleep(0.05);
        }
        proc_close(h);
        proc_envelope_close();
        sys_sleep(0.3);
        named = OpenJobObjectW(JOB_OBJECT_QUERY, FALSE, widen(name).c_str());
        check(named == nullptr, "the envelope's name goes with its last job");
        if (named) CloseHandle(named);
        std::error_code ec;
        std::filesystem::remove_all(std::filesystem::u8path(dir), ec);
    }
#else
    {   /* no CPU envelope on this OS (POSIX): none opens, and the status says so */
        std::string err;
        check(proc_envelope_open("vesuvius_orch_cpu_selftest_" + pid, err) != 0 && !proc_envelope_is_open() && !proc_caps().envelope,
              "no CPU envelope opens here");
    }
#endif
    {   /* an orchestrator under measured admission: its job runs inside its envelope and counts what it uses (POSIX:
         * outside any, counting its claim) */
        Config c = cfg;
        c.state_dir = tmp + "orch_cpu_admission_selftest_" + pid;
        c.port = 0;
        c.memory_reserve_gb = 0.5;
        c.cpu_warmup_s = 0;                          /* counted by measurement from its first steps */
        c.cpu_sample_s = 0.2;
        c.cpu_window_s = 2;
        c.cpu_headroom_threads = 0;
        c.mem_admission = "measured";
        c.mem_warmup_s = 0;                          /* counted by its hold from its first poll (the growth guard below) */
        c.mem_growth_guard = true;
        std::string err;
        {
            Orchestrator o;
            if (o.init(c, err) != 0) {
                std::fprintf(stderr, "  orch cpu admission: FAIL init: %s\n", err.c_str());
                proc_envelope_close();
                return fails + 1;
            }
            Json st = o.status();
            const Json *cpu = st.get("cpu");
            const Json *env = cpu ? cpu->get("envelope") : nullptr;
            bool enveloped = proc_caps().envelope;
            check(cpu && cpu->str("admission") == "measured" && env && env->flag("open") == enveloped, "the status shows measured admission and the envelope");
            const Json *mem = st.get("memory");
            check(mem && mem->str("admission") == "measured" && mem->get("measured_headroom_gb") && mem->get("claims_uncommitted_gb"),
                  "the status shows measured memory admission and what it frees");
            check(mem && mem->flag("growth_guard") && mem->get("growth_guard_gb") && mem->num("growth_guard_gb") == 0 && !mem->get("growth_guard_job"),
                  "the status shows the growth guard, 0 GB with no job running");
            Json spec = test_spec(self_exe, {"sleep", "20"}, 2.0);   /* 2 GB claimed, a few MB used: ~1.5 GB of growth */
            spec.get("resources")->set("threads", Json::number(4));
            int64_t id = o.submit(spec, err);
            check(wait_state(o, id, "running", 30), "the job runs");
            for (int k = 0; k < 60; k++) { o.tick(); sys_sleep(0.05); }       /* ~3 s of samples of a sleeping job */
            bool found = false;
            Json js = o.job_json(id, found);
            const Json *jc = js.get("cpu");
            if (enveloped) {
                check(jc && jc->str("envelope") == "inside", "it runs inside the envelope");
                check(jc && jc->num("counted_threads") < 0.5, "a sleeping 4-thread job counts its floor, not a thread");
                check(js.str("summary").find("cores of its 4 threads") != std::string::npos, "its summary says what it uses");
            } else {
                check(jc && jc->str("envelope") == "outside" && jc->num("counted_threads") == 4, "without an envelope a job counts its claim");
            }
            st = o.status();
            cpu = st.get("cpu");
            check(cpu && cpu->i64("threads_used") == (enveloped ? 1 : 4) && cpu->i64("threads_claimed") == 4,
                  "the status rounds the sum up: 1 used of 4 claimed (4 of 4 without an envelope)");
            mem = st.get("memory");
            check(mem && mem->i64("growth_guard_job") == id && mem->num("growth_guard_gb") > 1.0 && mem->num("growth_guard_gb") < 2.0,
                  "the running job's room to grow to its 2 GB claim is the growth guard, and the status names the job");
            check(mem && (mem->flag("valve") ||
                          std::fabs(mem->num("available_gb") - (mem->num("commit_free_gb") - mem->num("reserve_gb") -
                                                                mem->num("claimed_uncommitted_gb") - mem->num("growth_guard_gb"))) < 1e-6),
                  "available = free commit - reserve - counted claims - the growth guard");
            o.kill(id, err);
            wait_state(o, id, "cancelled", 30);
        }
        proc_envelope_close();
        if (!fails) {
            std::error_code ec;
            std::filesystem::remove_all(std::filesystem::u8path(c.state_dir), ec);
        }
    }
    std::fprintf(stderr, "  orch cpu admission: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

/* the CPU autopilot (2026-10-13): the kind matches the claim audit's, the learned request, a run's fraction, admission at
 * the request, the warm-up count, and an orchestrator that learns a kind from three runs and admits the fourth at it */
static int cpu_autopilot_selftest(const std::string &self_exe)
{
    int fails = 0;
    auto check = [&](bool ok, const char *why) { if (!ok) { std::fprintf(stderr, "  orch cpu autopilot: FAIL %s\n", why); fails++; } };
    check(job_cpu_kind("fl_sweep pherc0483a_c21_z11008 fixer", "fl_sweep") == "fl_sweep | fl_sweep <box> fixer", "kind: a sweep fixer");
    check(job_cpu_kind("pherc0483b_c21_z07936 mesh_band_z09472_09856_part_z09600_09728_y03840_03968_x03712",
                       "region_job:pherc0483b_c21_z07936") == "region_job:* | <box> mesh_band", "kind: a mesh part");
    check(job_cpu_kind("pherc0826_21cube f0_band_z04480_04608_part00126_00189", "region_job:pherc0826_21cube") ==
          "region_job:* | <box> f0_band", "kind: an F0 band");
    check(job_cpu_kind("x G12k b3_w2 (note) [tag] 17", "o") == "o | x G1#k <blk> #", "kind: digits after a letter stay, ids go");
    Config cfg;
    cfg.cpu_admission = "measured";
    cfg.cpu_autopilot = true;
    double p90 = 0;
    check(cpu_learned_request({0.05, 0.04, 0.06}, 32, cfg, &p90) == 3 && std::fabs(p90 - 0.06) < 1e-12, "request: ceil(32 x 0.06 x 1.1) = 3");
    check(cpu_learned_request({0.05, 0.04}, 32, cfg, &p90) == 0 && p90 < 0, "two runs: not yet, the claim");
    check(cpu_learned_request({0.0, 0.0, 0.0}, 8, cfg, nullptr) == 1, "an idle kind asks for one thread");
    check(cpu_learned_request({1.0, 0.9, 1.2}, 8, cfg, nullptr) == 8, "a busy kind asks for its claim, never more");
    {
        std::vector<double> f(25, 0.1);
        for (int k = 0; k < 5; k++) f[(size_t)k] = 0.9;    /* old busy runs fall out of the last 20 */
        check(cpu_learned_request(f, 10, cfg, nullptr) == 2, "the last cpu_autopilot_runs runs only: ceil(10 x 0.1 x 1.1)");
    }
    {
        Job j; j.state = "succeeded"; j.exit_code = 0; j.threads = 32; j.started = "2026-10-13T00:00:00Z"; j.ended = "2026-10-13T00:10:00Z";
        j.cpu_peak = 1.5;
        check(std::fabs(job_cpu_fraction(j, cfg) - 1.5 / 32) < 1e-12, "fraction: its peak over its claim");
        j.cpu_peak = -1;
        check(job_cpu_fraction(j, cfg) < 0, "a long run without a peak is no measurement");
        j.ended = "2026-10-13T00:00:20Z"; j.cpu_s = 10;
        check(std::fabs(job_cpu_fraction(j, cfg) - 0.5 / 32) < 1e-12, "a short run: its mean cores");
        j.state = "failed";
        check(job_cpu_fraction(j, cfg) < 0, "a failed run teaches nothing");
    }
    {   /* admission at the request; the warm-up counts it, raised by what the job uses */
        Machine m; m.commit_free_gb = 100; m.commit_total_gb = 200; m.cores = 16;      /* cap 8 less a headroom of 4 */
        Job q; q.id = 1; q.mem_gb = 1; q.threads = 32;
        Usage u; u.threads = 1;
        auto dec = plan_admission({&q}, u, m, cfg);
        check(!dec[0].launch, "a 32-thread claim waits for the 3 free threads");
        q.cpu_request = 3;
        dec = plan_admission({&q}, u, m, cfg);
        check(dec[0].launch, "admitted at its request of 3");
        Job r; r.threads = 32; r.state = "running"; r.started_at = 1000; r.envelope = 1; r.admitted_threads = 3;
        check(job_counted_threads(r, cfg, 1001, true) == 3, "in its warm-up it counts its request");
        r.cpu_cores = 5.0;
        check(job_counted_threads(r, cfg, 1001, true) == 6, "raised at once by what it uses: ceil(5 x 1.1)");
    }
    const std::string tmp = sys_temp_dir();
    Config c = cfg;
    c.state_dir = tmp + "orch_cpu_autopilot_selftest_" + std::to_string(sys_pid());
    c.port = 0;
    c.memory_reserve_gb = 0.5;
    c.cpu_warmup_s = 0;
    /* records keep whole seconds and a run counts as short up to 3 x cpu_sample_s: a probe that crosses a second
     * boundary reads 1 s, so the step is 1 s (at 0.2 s such a probe was not learned -- 2 of 3 runs failed) */
    c.cpu_sample_s = 1.0;
    c.cpu_window_s = 4;
    std::string err;
    {
        Orchestrator o;
        if (o.init(c, err) != 0) {
            std::fprintf(stderr, "  orch cpu autopilot: FAIL init: %s\n", err.c_str());
            proc_envelope_close();
            return fails + 1;
        }
        auto probe = [&](const std::vector<std::string> &args) {
            Json s = test_spec(self_exe, args);
            s.set("name", Json::string("autopilot probe"));
            s.get("resources")->set("threads", Json::number(8));
            return s;
        };
        std::vector<int64_t> probes;
        for (int k = 0; k < 3; k++) {
            int64_t id = o.submit(probe({"exit", "0"}), err);
            probes.push_back(id);
            check(wait_state(o, id, "succeeded", 30), "a probe run of the kind succeeds");
        }
        int64_t sleeper = o.submit(test_spec(self_exe, {"sleep", "30"}), err);
        check(wait_state(o, sleeper, "running", 30), "a sleeper runs");
        Json w = probe({"exit", "0"});
        Json after = Json::array();
        after.push(Json::number((double)sleeper));
        w.set("after", after);
        int64_t fourth = o.submit(w, err);
        for (int k = 0; k < 10; k++) { o.tick(); sys_sleep(0.02); }
        bool found = false;
        Json js = o.job_json(fourth, found);
        const Json *jc = js.get("cpu");
        check(jc && jc->i64("learned_runs") == 3 && jc->i64("request_threads") == 1,
              "the fourth run of the kind asks for 1 thread, learned from three idle runs");
        if (!(jc && jc->i64("learned_runs") == 3 && jc->i64("request_threads") == 1)) {   /* what it learned from */
            std::fprintf(stderr, "    fourth: %s\n", jc ? jc->dump().c_str() : "(no cpu)");
            for (int64_t pid : probes) {
                Json pj = o.job_json(pid, found);
                std::fprintf(stderr, "    probe %lld: %s started %s ended %s cpu_s %.4f peak %s exit %lld\n", (long long)pid,
                             pj.str("state").c_str(), pj.str("started").c_str(), pj.str("ended").c_str(), pj.num("cpu_s"),
                             pj.get("cpu_peak_cores") ? pj.get("cpu_peak_cores")->dump().c_str() : "-", (long long)pj.i64("exit_code", -9));
            }
        }
        Json st = o.status();
        const Json *cpu = st.get("cpu");
        check(cpu && cpu->flag("autopilot") && cpu->i64("autopilot_keys") >= 1 && cpu->i64("queued_threads_requested") < cpu->i64("queued_threads_claimed"),
              "the status shows the autopilot and what the queue asks for against its claims");
        o.kill(sleeper, err);
        wait_state(o, fourth, "blocked", 30);
    }
    proc_envelope_close();
    if (!fails) {
        std::error_code ec;
        std::filesystem::remove_all(std::filesystem::u8path(c.state_dir), ec);
    }
    std::fprintf(stderr, "  orch cpu autopilot: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

/* bounded backfill (2026-10-13): off by default; a small job starts in what a waiting job reserves; the pool bounds it,
 * running backfilled jobs fill it, what is really free limits it, and a job that needs a card never backfills */
static int backfill_selftest()
{
    int fails = 0;
    auto check = [&](bool ok, const char *why) { if (!ok) { std::fprintf(stderr, "  orch backfill: FAIL %s\n", why); fails++; } };
    Config cfg;
    cfg.memory_reserve_gb = 10;
    cfg.cpu_fraction = 0.5;
    Machine m;
    m.commit_free_gb = 110;                        /* 100 GB available */
    m.commit_total_gb = 400;
    m.cores = 16;                                  /* cap 8 threads */
    auto mk = [](int64_t id, double mem, int threads, int prio) {
        Job j; j.id = id; j.mem_gb = mem; j.threads = threads; j.priority = prio; return j;
    };
    auto launched = [](const std::vector<Decision> &d) {
        std::vector<int64_t> v;
        for (const auto &x : d) if (x.launch) v.push_back(x.id);
        return v;
    };
    Job head = mk(1, 76, 4, 9), head2 = mk(2, 76, 4, 9), small = mk(3, 4, 1, 5), small2 = mk(4, 6, 1, 5), big = mk(5, 20, 1, 5);
    auto dec = plan_admission({&head, &head2, &small, &small2, &big}, Usage(), m, cfg);
    check(launched(dec) == std::vector<int64_t>{1}, "off: the head runs, everything behind the second head's reservation waits");
    cfg.backfill_max_gb = 8;
    cfg.backfill_max_threads = 2;
    cfg.backfill_pool_gb = 8;
    cfg.backfill_pool_threads = 4;
    dec = plan_admission({&head, &head2, &small, &small2, &big}, Usage(), m, cfg);
    check(launched(dec) == std::vector<int64_t>({1, 3}), "on: one small job backfills; the 8 GB pool has no room for the second");
    bool flagged = false, head2_waits = false;
    for (const auto &x : dec) {
        if (x.id == 3) flagged = x.backfill;
        if (x.id == 2) head2_waits = !x.launch;
    }
    check(flagged && head2_waits, "the backfilled launch is marked; the head it backfills behind still waits");
    Usage u;
    u.backfill_gb = 6;
    u.backfill_threads = 1;
    dec = plan_admission({&head, &head2, &small}, u, m, cfg);
    check(launched(dec) == std::vector<int64_t>{1}, "a running backfilled job fills the pool: no room for 4 GB in the 2 GB left");
    head.mem_gb = 98;
    dec = plan_admission({&head, &head2, &small}, Usage(), m, cfg);
    check(launched(dec) == std::vector<int64_t>{1}, "what is really free limits it: 2 GB left after the head");
    head.mem_gb = 76;
    small.gpu = "any";
    cfg.gpus = {{"pro6000", 0, 96, ""}};
    dec = plan_admission({&head, &head2, &small}, Usage(), m, cfg);
    check(launched(dec) == std::vector<int64_t>{1}, "a job that needs a card never backfills");
    std::fprintf(stderr, "  orch backfill: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

/* the log tail (2026-10-13): a stalled disk holds back its own jobs' lines and endings, never a tick */
static int tail_selftest(const std::string &self_exe)
{
    int fails = 0;
    auto check = [&](bool ok, const char *why) { if (!ok) { std::fprintf(stderr, "  orch log tail: FAIL %s\n", why); fails++; } };
    check(volume_of("D:\\work\\x.log") == "D:" && volume_of("g:/x") == "G:" && volume_of("\\\\srv\\share\\x\\y") == "\\\\srv\\share" &&
          volume_of("logs\\x.log").empty(), "volumes: a drive, a share, a relative path");
    const std::string tmp = sys_temp_dir();
    std::string dir = tmp + "orch_tail_selftest_" + std::to_string(sys_pid());
    make_dirs(dir);
    {   /* one read: whole lines, a partial last line, a shorter log, nothing new, an exit file that is not there */
        std::string p = dir + ORCH_SEP "t.log";
        FILE *f = sys_fopen(p, "wb");
        if (f) { std::fputs("one\ntwo\npart", f); std::fclose(f); }
        TailRequest q;
        q.id = 1;
        q.path = p;
        TailResult r;
        tail_read(q, r);
        check(r.consumed == 8 && r.text == "one\ntwo\n" && r.eof && !r.reset, "whole lines read, the partial one left, the end seen");
        q.offset = 100;
        TailResult r2;
        tail_read(q, r2);
        check(r2.reset && r2.consumed == 0, "a log shorter than its offset is read again from 0");
        q.offset = 12;
        TailResult r3;
        tail_read(q, r3);
        check(!r3.reset && r3.consumed == 0 && r3.eof, "nothing new: the end");
        TailRequest e;
        e.exit = true;
        e.path = dir + ORCH_SEP "none.json";
        TailResult r4;
        tail_read(e, r4);
        check(r4.exit && !r4.have, "an exit file that is not there");
    }
    Config c;
    c.state_dir = dir + ORCH_SEP "state";
    c.port = 0;
    c.memory_reserve_gb = 0.5;
    c.tail_wait_s = 0.05;
    std::string err;
    std::mutex hm;                                        /* the stalled disk: declared before the orchestrator, which */
    std::string stall_part;                               /* joins its readers before these go */
    int stall_ms = 0, stalls = 0;
    {
        Orchestrator o;
        if (o.init(c, err) != 0) {
            std::fprintf(stderr, "  orch log tail: FAIL init: %s\n", err.c_str());
            return fails + 1;
        }
        o.test_tail_hook([&](const std::string &path) {
            int ms = 0;
            {
                std::lock_guard<std::mutex> g(hm);
                if (stall_ms > 0 && !stall_part.empty() && path.find(stall_part) != std::string::npos) { ms = stall_ms; stall_ms = 0; stalls++; }
            }
            if (ms > 0) sys_sleep(ms / 1000.0);
        });
        auto worst_tick = [&](double seconds) {
            double worst = 0, end = now_seconds() + seconds;
            while (now_seconds() < end) {
                double t0 = now_seconds();
                o.tick();
                worst = std::max(worst, now_seconds() - t0);
                sys_sleep(0.02);
            }
            return worst;
        };
        int64_t id = o.submit(test_spec(self_exe, {"lines", "1200", "[orch] stage one", "hello"}), err);
        check(wait_state(o, id, "running", 30), "the logging job runs");
        { std::lock_guard<std::mutex> g(hm); stall_part = ORCH_SEP + std::to_string(id) + ".log"; stall_ms = 2000; }
        double worst = worst_tick(1.5);
        check(worst < 0.5, "a log read stalled for 2 s holds no tick for more than 0.5 s");
        check(wait_state(o, id, "succeeded", 30), "the job ends once its disk answers");
        bool found = false;
        Json js = o.job_json(id, found);
        check(stalls == 1 && js.str("stage") == "one" && js.str("last_line") == "hello", "its lines were read before it ended");
        int64_t ex = o.submit(test_spec(self_exe, {"exit", "3"}), err);
        { std::lock_guard<std::mutex> g(hm); stall_part = ORCH_SEP "exits" ORCH_SEP + std::to_string(ex); stall_ms = 1500; stalls = 0; }
        worst = worst_tick(1.0);
        check(worst < 0.5 && o.state_of(ex) == "running", "a job whose exit file is not read yet waits, and the ticks go on");
        check(wait_state(o, ex, "failed", 30), "it ends when its exit file is read");
        js = o.job_json(ex, found);
        check(stalls == 1 && js.str("reason") == "exit 3", "with its code");
        o.test_tail_hook(nullptr);
    }
    if (!fails) {
        std::error_code ec;
        std::filesystem::remove_all(std::filesystem::u8path(dir), ec);
    }
    std::fprintf(stderr, "  orch log tail: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

/* the cards (2026-10-16; the user: "Why do we have jobs waiting for the pro6000 when I can't figure out what's running on
 * the pro6000?"): /api/status gpus[] names the job on each card and whether it has the card open (the driver's compute
 * processes; here a sample the test supplies), the jobs waiting for the card with their reasons, and the next job an idle
 * card goes first for; the dashboard draws them. The box has one thread, so the jobs below wait for CPU or a card. The
 * scratch state is removed after a pass. */
static int cards_selftest(const std::string &self_exe)
{
    int fails = 0;
    auto check = [&](bool ok, const char *why) { if (!ok) { std::fprintf(stderr, "  orch cards: FAIL %s\n", why); fails++; } };
    const std::string tmp = sys_temp_dir();
    Config cfg;
    cfg.state_dir = tmp + "orch_cards_selftest_" + std::to_string(sys_pid());
    cfg.port = 0;
    cfg.memory_reserve_gb = 0.5;
    cfg.cpu_fraction = 1e-6;                      /* one thread for the whole box */
    cfg.gpus = {{"pro6000", 1, 96, "GPU-selftest-6000"}, {"pro4000", 0, 24, "GPU-selftest-4000"}};
    cfg.gpu_first_max_gb = 32;
    cfg.gpu_first_max_threads = 4;
    auto gpu_spec = [&](const std::vector<std::string> &args, const char *card, int priority) {
        Json s = test_spec(self_exe, args);
        s.get("resources")->set("gpu", Json::string(card));
        s.set("priority", Json::number(priority));
        return s;
    };
    std::string err;
    {
        Orchestrator o;
        if (o.init(cfg, err) != 0) { std::fprintf(stderr, "  orch cards: FAIL init: %s\n", err.c_str()); return fails + 1; }
        int64_t holder = o.submit(gpu_spec({"sleep", "60"}, "pro6000", 5), err);
        check(wait_state(o, holder, "running", 30), "a job runs on the pro6000 (and takes the box's one thread)");
        int64_t waiter = o.submit(gpu_spec({"exit", "0"}, "pro6000", 4), err);
        int64_t next4 = o.submit(gpu_spec({"exit", "0"}, "pro4000", 2), err);
        o.tick();
        o.tick();
        bool found = false;
        std::string held = "waiting for gpu pro6000 (in use by job " + std::to_string(holder) + ")";
        check(o.job_json(waiter, found).str("reason") == held, "a job waiting for a busy card names the job on it");
        check(o.job_json(next4, found).str("reason").find("next on the idle pro4000") != std::string::npos,
              "the idle pro4000's next job says it goes first");
        Json st = o.status();
        const Json *gpus = st.get("gpus");
        const Json *g6 = gpus && gpus->a.size() == 2 ? &gpus->a[0] : nullptr;
        const Json *g4 = gpus && gpus->a.size() == 2 ? &gpus->a[1] : nullptr;
        check(g6 && g4 && g6->str("name") == "pro6000" && g6->flag("busy") && g4->str("name") == "pro4000" && !g4->flag("busy"),
              "the cards: the pro6000 busy, the pro4000 free");
        const Json *on = g6 ? g6->get("jobs") : nullptr;
        check(on && on->a.size() == 1 && on->a[0].i64("id") == holder && on->a[0].str("owner") == "selftest" && on->a[0].i64("priority") == 5,
              "the status names the job on the card");
        check(on && on->a.size() == 1 && on->a[0].get("on_card") && on->a[0].get("on_card")->type == Json::Null,
              "without the driver's sample, whether it has the card open is not known");
        const Json *w6 = g6 ? g6->get("waiting") : nullptr;
        check(w6 && w6->a.size() == 1 && w6->a[0].i64("id") == waiter && g6->i64("waiting_count") == 1 && w6->a[0].str("reason") == held,
              "the status lists who waits for the card, with the reason");
        const Json *w4 = g4 ? g4->get("waiting") : nullptr;
        check(g4 && g4->i64("next_job") == next4 && w4 && w4->a.size() == 1 && w4->a[0].flag("next"), "the idle card names its next job");
        check(g6 && !g6->get("card") && st.get("gpu_first") && st.get("gpu_first")->flag("on"), "no sampler: no card load; idle card first is on");
        /* the driver's sample: the holder's shim has the card open; then only another process does; then the driver fails */
        uint32_t shim = (uint32_t)o.job_json(holder, found).i64("shim_pid");
        GpuLoad load;
        load.ok = true; load.util_pct = 87; load.mem_util_pct = 40; load.mem_used_gb = 31.5; load.mem_total_gb = 95.6;
        load.compute_pids_ok = true; load.compute_pids = {4, shim};
        o.test_gpu_load("pro6000", load);
        st = o.status();
        g6 = &st.get("gpus")->a[0];
        const Json *card = g6->get("card");
        check(card && card->flag("ok") && card->num("util_pct") == 87 && card->num("mem_used_gb") == 31.5 && card->i64("compute_processes") == 2,
              "the card's live load");
        const Json *oc = g6->get("jobs")->a[0].get("on_card");
        check(shim && oc && oc->type == Json::Bool && oc->b, "the job has the card open");
        load.compute_pids = {4};
        o.test_gpu_load("pro6000", load);
        st = o.status();
        oc = st.get("gpus")->a[0].get("jobs")->a[0].get("on_card");
        check(oc && oc->type == Json::Bool && !oc->b, "the job holds the card but has not opened it");
        GpuLoad broken;
        broken.error = "no card uuid:GPU-selftest-6000";
        o.test_gpu_load("pro6000", broken);
        st = o.status();
        card = st.get("gpus")->a[0].get("card");
        oc = st.get("gpus")->a[0].get("jobs")->a[0].get("on_card");
        check(card && !card->flag("ok") && card->str("error") == broken.error && oc && oc->type == Json::Null, "a driver that does not answer says why");
        const Json *c4 = st.get("gpus")->a[1].get("card");
        check(c4 && !c4->flag("ok") && c4->str("error") == "no sample yet", "a card not sampled yet says so");
        check(dashboard_html().find("function gpuLine(g)") != std::string::npos && dashboard_html().find("map(gpuLine)") != std::string::npos,
              "the dashboard draws the card lines");
        /* the holder ends: the waiter takes the pro6000 */
        o.kill(holder, err);
        check(wait_state(o, waiter, "succeeded", 30), "the waiter runs once the card is free");
    }
    if (!fails) {
        std::error_code ec;
        std::filesystem::remove_all(std::filesystem::u8path(cfg.state_dir), ec);
    }
    std::fprintf(stderr, "  orch cards: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

/* after_ended (2026-10-16; vesuvius-c-4e's run reconcile): the rule as a pure function over every state, the spec and
 * the record, then a live service -- a dependent of a FAILED job runs (an `after` one is blocked), one of a running job
 * waits for it to end, an unknown id blocks, an archived one counts as ended, a requeued dependency is waited for
 * again, requeue sets and checks the field, and retention keeps a waiting job's after_ended dependency however old.
 * The scratch state is removed after a pass. */
static int after_ended_selftest(const std::string &self_exe)
{
    int fails = 0;
    auto check = [&](bool ok, const char *why) { if (!ok) { std::fprintf(stderr, "  orch after_ended: FAIL %s\n", why); fails++; } };
    {   /* the rule: ids 1-9 in the states below, next_id 10 (so 99 is unknown; next_id 100 makes 50 an archived one) */
        std::map<int64_t, Job> js;
        const char *states[] = {"succeeded", "failed", "cancelled", "blocked", "lost", "interrupted", "queued", "held", "running"};
        int64_t id = 1;
        for (const char *s : states) { Job x; x.id = id++; x.state = s; js[x.id] = x; }
        auto find = [&](int64_t k) -> const Job * { auto it = js.find(k); return it == js.end() ? nullptr : &it->second; };
        /* the archive (2026-11-17): 50 succeeded, 51 failed, 52 has no record, 53's record is not a final state */
        std::map<int64_t, std::string> archive = {{50, "succeeded"}, {51, "failed"}, {53, "running"}};
        int lookups = 0;
        std::function<std::string(int64_t)> archived = [&](int64_t k) {
            lookups++;
            auto it = archive.find(k);
            return it == archive.end() ? std::string() : it->second;
        };
        auto run = [&](std::vector<int64_t> after, std::vector<int64_t> ended, std::string &why, int64_t next_id = 10) {
            Job j; j.after = after; j.after_ended = ended;
            return job_dependencies(j, find, archived, next_id, why);
        };
        std::string why;
        check(run({}, {1, 2, 3, 4, 5, 6}, why) == DepState::ready && why.empty(), "any ended state will do, undecided ones too");
        check(run({}, {2, 7}, why) == DepState::waiting && why == "waiting for dependencies (job 7 to end)", "a queued one is waited for");
        check(run({}, {8}, why) == DepState::waiting && why == "waiting for dependencies (job 8 to end)", "a held one is waited for");
        check(run({}, {9}, why) == DepState::waiting && why == "waiting for dependencies (job 9 to end)", "a running one is waited for");
        check(run({}, {99}, why) == DepState::blocked && why == "dependency 99 is unknown", "an id not yet given blocks");
        check(run({}, {50}, why, 100) == DepState::ready, "an archived one (below next_id, not in memory) has ended");
        /* `after` an archived job (2026-11-17): its archived record decides; before, it stayed "unknown" and blocked */
        check(run({50}, {}, why, 100) == DepState::ready && why.empty(), "after: an archived job that succeeded satisfies it");
        check(run({51}, {}, why, 100) == DepState::blocked && why == "dependency 51 failed (archived)", "after: an archived failure blocks");
        check(run({52}, {}, why, 100) == DepState::blocked && why == "dependency 52 is unknown", "after: below next_id, no archived record");
        check(run({53}, {}, why, 100) == DepState::blocked && why == "dependency 53 is unknown", "after: an archived record not ended");
        lookups = 0;
        check(run({50}, {}, why) == DepState::blocked && why == "dependency 50 is unknown" && lookups == 0,
              "after: an id not given out yet is never looked up");
        check(run({1, 9}, {}, why, 100) == DepState::waiting && lookups == 0, "after: jobs in memory are never looked up");
        {
            Job j; j.after = {50};
            check(job_dependencies(j, find, nullptr, 100, why) == DepState::blocked && why == "dependency 50 is unknown",
                  "after: no archive lookup given, an archived id stays unknown");
        }
        /* `after` exactly as before, and the two together */
        check(run({1}, {}, why) == DepState::ready, "after: succeeded");
        check(run({2}, {}, why) == DepState::blocked && why == "dependency 2 failed", "after: failed blocks");
        check(run({6}, {}, why) == DepState::waiting && why == "waiting for dependency 6 (interrupted -- requeue or cancel it)", "after: undecided waits");
        check(run({9}, {}, why) == DepState::waiting && why == "waiting for dependencies", "after: running waits");
        check(run({99}, {}, why) == DepState::blocked && why == "dependency 99 is unknown", "after: unknown blocks");
        check(run({1}, {2}, why) == DepState::ready, "after succeeded + after_ended failed: ready");
        check(run({9}, {7}, why) == DepState::waiting && why == "waiting for dependencies", "an `after` wait is named first");
        check(run({2}, {9}, why) == DepState::blocked && why == "dependency 2 failed", "an `after` failure blocks whatever after_ended says");
        check(run({1}, {9}, why) == DepState::waiting && why == "waiting for dependencies (job 9 to end)", "after done, after_ended running");
    }
    {   /* the spec and the record */
        Json s = test_spec(self_exe, {"exit", "0"});
        Json ae = Json::array(); ae.push(Json::number(7)); ae.push(Json::number(9));
        s.set("after_ended", ae);
        Job j, back, plain;
        check(!job_from_spec(s, j) && j.after_ended == std::vector<int64_t>({7, 9}), "a spec's after_ended");
        j.id = 11;
        check(!job_from_json(job_to_json(j), back) && back.after_ended == std::vector<int64_t>({7, 9}), "the record keeps it");
        check(!job_from_spec(test_spec(self_exe, {"exit", "0"}), plain) && !job_to_json(plain).get("after_ended"),
              "a job without it writes no after_ended (records stay byte-identical)");
        Json bad = test_spec(self_exe, {"exit", "0"});
        bad.set("after_ended", Json::number(3));
        Job jb;
        check(job_from_spec(bad, jb) != nullptr, "after_ended must be an array");
        Json bad2 = test_spec(self_exe, {"exit", "0"});
        Json b2 = Json::array(); b2.push(Json::string("7"));
        bad2.set("after_ended", b2);
        check(job_from_spec(bad2, jb) != nullptr, "... of job ids");
    }
    const std::string tmp = sys_temp_dir();
    Config cfg;
    cfg.state_dir = tmp + "orch_after_ended_selftest_" + std::to_string(sys_pid());
    cfg.port = 0;
    cfg.memory_reserve_gb = 0.5;
    cfg.cores = 8;                                /* its stages run at once, whatever runs the test */
    cfg.max_records = 4;
    auto after_ended = [&](const std::vector<std::string> &args, std::vector<int64_t> ids) {
        Json s = test_spec(self_exe, args);
        Json ae = Json::array();
        for (int64_t k : ids) ae.push(Json::number((double)k));
        s.set("after_ended", ae);
        return s;
    };
    std::string err;
    {
        Orchestrator o;
        if (o.init(cfg, err) != 0) { std::fprintf(stderr, "  orch after_ended: FAIL init: %s\n", err.c_str()); return fails + 1; }
        bool found = false;
        /* a failed stage: its reconcile runs, an `after` dependent is blocked */
        int64_t stage = o.submit(test_spec(self_exe, {"exit", "5"}), err);
        int64_t reconcile = o.submit(after_ended({"exit", "0"}, {stage}), err);
        Json af = test_spec(self_exe, {"exit", "0"});
        Json dep = Json::array(); dep.push(Json::number((double)stage));
        af.set("after", dep);
        int64_t strict = o.submit(af, err);
        check(wait_state(o, stage, "failed", 30), "the stage fails");
        check(wait_state(o, reconcile, "succeeded", 30), "its after_ended dependent runs anyway");
        check(wait_state(o, strict, "blocked", 30), "its `after` dependent is blocked");
        /* requeue sets after_ended (and drops `after`): the blocked dependent runs on the failed stage's end */
        Json opts = Json::object();
        Json ids = Json::array(); ids.push(Json::number((double)stage));
        opts.set("after_ended", ids);
        opts.set("after", Json::array());
        check(o.requeue(strict, opts, err) && o.job_json(strict, found).get("after_ended") &&
              o.job_json(strict, found).get("after_ended")->a.size() == 1 && wait_state(o, strict, "succeeded", 30),
              "requeue sets after_ended; the job then runs on its ended stage");
        /* a running stage: its reconcile waits for it to end */
        int64_t sleeper = o.submit(test_spec(self_exe, {"sleep", "300"}), err);
        check(wait_state(o, sleeper, "running", 30), "a long stage runs");
        int64_t waits = o.submit(after_ended({"exit", "0"}, {sleeper}), err);
        for (int k = 0; k < 6; k++) { o.tick(); sys_sleep(0.02); }
        check(o.state_of(waits) == "queued" &&
              o.job_json(waits, found).str("reason") == "waiting for dependencies (job " + std::to_string(sleeper) + " to end)",
              "while it runs, the dependent waits and says for what");
        /* an id not yet given blocks; requeue refuses the job itself */
        int64_t typo = o.submit(after_ended({"exit", "0"}, {987654}), err);
        check(wait_state(o, typo, "blocked", 30) && o.job_json(typo, found).str("reason") == "dependency 987654 is unknown", "an unknown id blocks");
        Json own = Json::object();
        Json mine = Json::array(); mine.push(Json::number((double)typo));
        own.set("after_ended", mine);
        check(!o.requeue(typo, own, err) && err.find("other than the job itself") != std::string::npos, "requeue refuses the job itself");
        /* a requeued dependency is waited for again: the dependent arrives while the requeued run is held */
        int64_t flaky = o.submit(test_spec(self_exe, {"exit", "3"}), err);
        check(wait_state(o, flaky, "failed", 30), "a flaky stage fails");
        Json hold = Json::object();
        hold.set("hold", Json::boolean(true));
        check(o.requeue(flaky, hold, err) && o.state_of(flaky) == "held", "requeued, held");
        int64_t again = o.submit(after_ended({"exit", "0"}, {flaky}), err);
        for (int k = 0; k < 6; k++) { o.tick(); sys_sleep(0.02); }
        check(o.state_of(again) == "queued", "the dependent waits for the requeued run");
        HttpRequest rq;
        rq.method = "POST";
        rq.path = "/api/jobs/" + std::to_string(flaky) + "/release";
        check(o.handle(rq).status == 200, "release the requeued run");
        check(wait_state(o, flaky, "failed", 30) && wait_state(o, again, "succeeded", 30), "it fails again; the dependent runs");
        /* retention (max_records 4): a job that ended just now is kept while a waiting job names it, however many end after */
        int64_t recent = o.submit(test_spec(self_exe, {"exit", "0"}), err);
        check(wait_state(o, recent, "succeeded", 30), "a short stage ends");
        int64_t keeper = o.submit(after_ended({"exit", "0"}, {recent, sleeper}), err);
        for (int k = 0; k < 6; k++) {
            int64_t filler = o.submit(test_spec(self_exe, {"exit", "0"}), err);
            wait_state(o, filler, "succeeded", 30);
        }
        for (int k = 0; k < 5; k++) { o.tick(); sys_sleep(0.02); }
        check(o.state_of(keeper) == "queued", "the keeper waits for the sleeper");
        check(o.state_of(recent) == "succeeded", "its ended after_ended dependency stays in memory while it waits");
        /* an archived dependency has ended: a reconcile submitted late still runs */
        check(o.state_of(stage).empty(), "the old failed stage has been archived (nobody waits for it)");
        int64_t late = o.submit(after_ended({"exit", "0"}, {stage}), err);
        check(wait_state(o, late, "succeeded", 30), "a job after_ended on an archived job runs");
        o.kill(sleeper, err);
        /* Both dependents can finish in one tick. With max_records=4, the older
         * one may already be archived before the test observes state_of(). */
        auto succeeded = [&](int64_t id) {
            double deadline = now_seconds() + 30;
            while (now_seconds() < deadline) {
                o.tick();
                if (o.state_of(id) == "succeeded") return true;
                std::string text;
                Json archived;
                if (store_read(cfg.state_dir + "_archive" ORCH_SEP "jobs" ORCH_SEP + std::to_string(id) + ".json", text) &&
                    !json_parse(text, archived) && archived.str("state") == "succeeded" && archived.i64("exit_code") == 0)
                    return true;
                sys_sleep(0.05);
            }
            return false;
        };
        check(succeeded(waits) && succeeded(keeper), "once the sleeper ends, both run (including archived outcomes)");
        o.flush_files(30);
    }
    if (!fails) {
        std::error_code ec;
        std::filesystem::remove_all(std::filesystem::u8path(cfg.state_dir), ec);
        std::filesystem::remove_all(std::filesystem::u8path(cfg.state_dir + "_archive"), ec);
    }
    std::fprintf(stderr, "  orch after_ended: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

/* offloading and interactive places (2026-11-03; the user: "With the new 2.5 gigabit connection working correctly, it now
 * makes sense to use the worker for ink inference and close-ups. Allow this to happen in the orch." -- "they should continue
 * to get priority over other non-interactive jobs, even on the worker"). Pure admission: an offloaded job goes to the worker
 * first (no card or memory here needed), here when the worker's slot is full, down or switched off (its reason says why);
 * an interactive job has the slot's extra places, a batch job never; the controller's claim. The spec: offload with a
 * machine, an adopted process or a bad claim is refused; a record keeps offload and the placement. Live: an offloaded
 * run is told its machine, claims 2 GB here, holds the machine's slot and takes no thread here; a run that exits 75 there
 * marks the machine down and runs again here under its id; offload off / on through the API; the state file keeps it. */
static int offload_selftest(const std::string &self_exe)
{
    int fails = 0;
    auto check = [&](bool ok, const char *why) { if (!ok) { std::fprintf(stderr, "  orch offload: FAIL %s\n", why); fails++; } };
    RemoteMachine worker;
    worker.name = "worker"; worker.ssh = "worker"; worker.slot = "worker_gpu"; worker.arch = "aarch64"; worker.gpus = {"gpu0"};
    {   /* pure admission */
        Config cfg;
        cfg.memory_reserve_gb = 10;
        cfg.cpu_fraction = 0.75;
        cfg.gpus = {{"pro6000", 0, 96, ""}, {"pro4000", 1, 24, ""}};
        cfg.slots["worker_gpu"] = 2;
        cfg.slot_interactive_extra["worker_gpu"] = 1;
        cfg.offload_machines = {"worker"};
        cfg.interactive_owners = {"annotator"};
        cfg.machines.machines = {worker};
        Machine m;
        m.commit_free_gb = 110;
        m.commit_total_gb = 400;
        m.cores = 8;                               /* cap 6 threads */
        auto mk = [](int64_t id, const char *owner, int prio = 0) {
            Job j; j.id = id; j.owner = owner; j.mem_gb = 24; j.threads = 4; j.priority = prio; j.gpu = "any"; j.offload = true; return j;
        };
        Job ink = mk(1, "annotator", 9);
        auto dec = plan_admission({&ink}, Usage(), m, cfg);
        check(dec[0].launch && dec[0].machine == "worker" && dec[0].gpu.empty(), "an offloaded job goes to the worker first, with no card here");
        Machine tight = m;
        tight.commit_free_gb = 11;                 /* 1 GB above the reserve: nothing local fits */
        dec = plan_admission({&ink}, Usage(), tight, cfg);
        check(dec[0].launch && dec[0].machine == "worker", "the worker placement needs no memory here beyond the controller's 2 GB");
        Job big = ink;
        big.offload_mem_gb = 8;
        dec = plan_admission({&big}, Usage(), tight, cfg);
        check(!dec[0].launch && dec[0].reason.find("not offloaded (worker: its controller's claim here does not fit") != std::string::npos,
              "a controller claim over 2 GB waits for memory here");
        Usage full;
        full.slots["worker_gpu"] = 2;                 /* its capacity: batch work is full there */
        Job batch = mk(2, "fl-lane");
        dec = plan_admission({&batch}, full, m, cfg);
        check(dec[0].launch && dec[0].machine.empty() && !dec[0].gpu.empty(), "a batch offloaded job runs here when the worker's slot is full");
        dec = plan_admission({&ink}, full, m, cfg);
        check(dec[0].launch && dec[0].machine == "worker", "an interactive job has the slot's extra place");
        Usage fuller = full;
        fuller.slots["worker_gpu"] = 3;               /* capacity 2 + the 1 extra */
        dec = plan_admission({&ink}, fuller, m, cfg);
        check(dec[0].launch && dec[0].machine.empty() && !dec[0].gpu.empty(), "the extra places used up: here");
        fuller.gpus_busy["pro6000"] = fuller.gpus_busy["pro4000"] = true;
        fuller.gpu_jobs["pro6000"] = {7};
        fuller.gpu_jobs["pro4000"] = {8};
        dec = plan_admission({&ink}, fuller, m, cfg);
        check(!dec[0].launch && dec[0].reason.find("waiting for gpu any") == 0 &&
              dec[0].reason.find("not offloaded (worker: slot worker_gpu is full)") != std::string::npos, "nowhere to run: the reason says both");
        Usage down;
        down.offload_blocked["worker"] = "down until 2026-11-03T06:00:00Z (exit 75)";
        dec = plan_admission({&ink}, down, m, cfg);
        check(dec[0].launch && dec[0].machine.empty() && !dec[0].gpu.empty(), "a machine down for offloading: here");
        /* priority within the slot: a batch worker job of priority 95 takes the last place of the capacity; the interactive one
         * (priority 9) still starts, in its extra place, and a second batch job waits */
        Usage one;
        one.slots["worker_gpu"] = 1;
        Job b95 = mk(3, "fl-lane", 95);
        b95.offload = false;
        b95.machine = "worker";
        b95.gpu = "none";
        b95.mem_gb = 0.25;
        b95.slots = {"worker_gpu"};
        Job b94 = b95;
        b94.id = 4;
        b94.priority = 94;
        dec = plan_admission({&ink, &b95, &b94}, one, m, cfg);
        check(dec.size() == 3 && dec[0].id == 3 && dec[0].launch && dec[1].id == 4 && !dec[1].launch &&
              dec[1].reason == "waiting for slot worker_gpu (machine worker)" && dec[2].id == 1 && dec[2].launch && dec[2].machine == "worker",
              "batch work never takes the interactive place; interactive work does not wait for batch work");
        Job imach = b94;                           /* an interactive job ON the machine has the extra place too */
        imach.owner = "annotator";
        dec = plan_admission({&imach}, full, m, cfg);
        check(dec[0].launch, "an interactive machine job has the extra place");
        /* interactive work keeps its places, whatever the numeric priority: three interactive jobs waiting for a slot of
         * capacity 2 + 1 interactive place keep all three from batch jobs of priority 95 and 94; a batch OFFLOADED job
         * then runs here */
        Job i1 = mk(11, "annotator", 9), i2 = mk(12, "annotator", 9), i3 = mk(13, "annotator", 9);
        Job boff = mk(14, "fl-lane", 50);
        dec = plan_admission({&b95, &b94, &boff, &i1, &i2, &i3}, Usage(), m, cfg);
        check(dec.size() == 6 && dec[0].id == 3 && !dec[0].launch && dec[0].reason.find("its places are kept for 3 interactive jobs") != std::string::npos &&
              dec[1].id == 4 && !dec[1].launch && dec[2].id == 14 && dec[2].launch && dec[2].machine.empty() &&
              dec[3].launch && dec[3].machine == "worker" && dec[4].launch && dec[4].machine == "worker" && dec[5].launch && dec[5].machine == "worker",
              "waiting interactive jobs keep the machine's places from batch work of any priority");
        dec = plan_admission({&b95, &b94, &i1}, Usage(), m, cfg);
        check(dec[0].launch && dec[1].launch && dec[2].launch && dec[2].machine == "worker",
              "one interactive job keeps only the place it needs: both batch jobs still start");
        Config none = cfg;
        none.offload_machines.clear();
        dec = plan_admission({&ink}, Usage(), m, none);
        check(dec[0].launch && dec[0].machine.empty(), "no offload machine configured: here");
        /* step 0 (probed card memory): 30 GB free on the worker and 24 GB needed by default -- the first offloaded job goes
         * there, the second (6 GB left) runs here and says why; a job stating gpu_mem_gb is held to its own need */
        Config probed = cfg;
        probed.offload_min_gpu_free_gb = 24;
        Usage card;
        card.machine_gpu_free_gb["worker"] = 30;
        Job k1 = mk(21, "annotator", 9), k2 = mk(22, "annotator", 9);
        dec = plan_admission({&k1, &k2}, card, m, probed);
        check(dec[0].launch && dec[0].machine == "worker" && dec[1].launch && dec[1].machine.empty(),
              "the probed card memory takes one 24 GB job; the next runs here");
        Job small = mk(23, "annotator", 9);
        small.gpu_mem_gb = 8;
        card.machine_gpu_free_gb["worker"] = 10;
        dec = plan_admission({&small}, card, m, probed);
        check(dec[0].launch && dec[0].machine == "worker", "a job's own gpu_mem_gb (8) fits 10 GB free");
        card.machine_gpu_free_gb["worker"] = 6;
        card.gpus_busy["pro6000"] = card.gpus_busy["pro4000"] = true;
        card.gpu_jobs["pro6000"] = {7};
        card.gpu_jobs["pro4000"] = {8};
        dec = plan_admission({&small}, card, m, probed);
        check(!dec[0].launch && dec[0].reason.find("not offloaded (worker: 6 GB of its card memory free, 8 needed)") != std::string::npos,
              "too little card memory there: the reason says how much");
        Usage unknown;                             /* no fresh probe: no check */
        dec = plan_admission({&small}, unknown, m, probed);
        check(dec[0].launch && dec[0].machine == "worker", "an unprobed machine is not held to card memory");
        /* the probe's answer, ssh's own warning line first */
        MachineProbe mp;
        check(machine_probe_parse("Warning: Permanently added 'worker' to the list of known hosts.\r\n235520, 254464, 3\n@@\n"
                                  "0.01 0.02 0.03 1/700 4242\n@@\n72\n@@\n500000000\n@@\n240000000\n@@\n", mp) == 0 &&
              std::fabs(mp.gpu_free_gb - 230.0) < 1e-6 && std::fabs(mp.gpu_total_gb - 248.5) < 1e-6 && mp.gpu_util_pct == 3 &&
              std::fabs(mp.load1 - 0.01) < 1e-9 && mp.cores == 72 && std::fabs(mp.mem_available_gb - 476.837) < 0.001 &&
              std::fabs(mp.gpu_numa_free_gb - 228.882) < 0.001, "a probe's answer parses (card, load, cores, memory, node 1)");
        MachineProbe none_card;
        check(machine_probe_parse("@@\n0.1\n@@\n4\n@@\n1\n@@\n@@\n", none_card) == 0 && none_card.gpu_free_gb < 0 && machine_probe_parse("230, 248, 3\n@@\n", none_card) == -1,
              "no card line, or a short answer, is refused");
    }
    {   /* the spec and the record */
        auto refused = [](const Json &s, const char *says) {
            Job j;
            const char *e = job_from_spec(s, j);
            return e && std::string(e).find(says) != std::string::npos;
        };
        auto off = [&](const std::vector<std::string> &args) {
            Json s = test_spec(self_exe, args, 24);
            s.get("resources")->set("offload", Json::boolean(true));
            s.get("resources")->set("gpu", Json::string("any"));
            return s;
        };
        Json s = off({"exit", "0"});
        s.get("resources")->set("machine", Json::string("worker"));
        s.get("resources")->set("gpu", Json::string("none"));
        s.get("resources")->set("mem_gb", Json::number(0.25));
        check(refused(s, "names its machine"), "offload on a job ON a machine is refused");
        s = off({"exit", "0"});
        s.set("pid", Json::number(4));
        check(refused(s, "adopted process"), "an adopted process cannot be offloaded");
        s = off({"exit", "0"});
        s.get("resources")->set("offload_mem_gb", Json::number(65));
        check(refused(s, "offload_mem_gb"), "a controller claim over 64 GB is refused");
        s = off({"exit", "0"});
        s.get("resources")->set("offload", Json::string("yes"));
        check(refused(s, "must be a boolean"), "offload must be a boolean");
        Job j, back;
        check(!job_from_spec(off({"exit", "0"}), j) && j.offload && std::fabs(j.offload_mem_gb - kOffloadClaimDefaultGb) < 1e-9, "a good spec");
        j.id = 9;
        j.placed = "worker"; j.placed_slot = "worker_gpu"; j.placed_local_gb = 24; j.mem_gb = 2;
        const char *e = job_from_json(job_to_json(j), back);
        check(!e && back.offload && back.placed == "worker" && back.placed_slot == "worker_gpu" && std::fabs(back.placed_local_gb - 24) < 1e-9 &&
              job_run_slots(back) == std::vector<std::string>{"worker_gpu"} && job_run_machine(back) == "worker", "the record keeps the placement");
        Job plain;
        check(!job_from_spec(test_spec(self_exe, {"exit", "0"}), plain) && !job_to_json(plain).get("resources")->get("offload") &&
              !job_to_json(plain).get("placed"), "a job that is not offloaded writes no offload fields");
    }
    const std::string tmp = sys_temp_dir();
    Config cfg;
    cfg.state_dir = tmp + "orch_offload_selftest_" + std::to_string(sys_pid());
    cfg.port = 0;
    cfg.memory_reserve_gb = 0.5;
    cfg.cpu_fraction = 1e-6;                      /* one thread for the whole box */
    cfg.gpus = {{"testcard", 0, 1, ""}};
    cfg.slots["worker_gpu"] = 1;
    cfg.slot_interactive_extra["worker_gpu"] = 1;
    cfg.offload_machines = {"worker"};
    cfg.interactive_owners = {"annotator"};
    cfg.offload_down_s = 600;
    cfg.machines.machines = {worker};
    std::string err;
    auto offspec = [&](const std::vector<std::string> &args, const char *owner = "selftest") {
        Json s = test_spec(self_exe, args, 3);
        s.get("resources")->set("offload", Json::boolean(true));
        s.get("resources")->set("gpu", Json::string("any"));
        s.set("owner", Json::string(owner));
        s.set("mem_cap", Json::boolean(false));
        return s;
    };
    {
        Orchestrator o;
        if (o.init(cfg, err) != 0) { std::fprintf(stderr, "  orch offload: FAIL init: %s\n", err.c_str()); return fails + 1; }
        bool found = false;
        /* the box's one thread is taken: an offloaded job still starts, on the worker, told its machine, with no card here */
        int64_t sleeper = o.submit(test_spec(self_exe, {"sleep", "60"}), err);
        check(wait_state(o, sleeper, "running", 30), "the local sleeper runs");
        int64_t a = o.submit(offspec({"print_sleep", "offloaded", "8"}), err);
        check(wait_state(o, a, "running", 30), "an offloaded job runs while the box has no thread to spare");
        o.tick();
        Json aj = o.job_json(a, found);
        check(aj.str("placed") == "worker" && aj.str("placed_slot") == "worker_gpu" && std::fabs(aj.get("resources")->num("mem_gb") - 2) < 1e-9 &&
              std::fabs(aj.num("placed_local_gb") - 3) < 1e-9 && aj.str("gpu_assigned").empty(),
              "the run is placed on the worker: its slot, a 2 GB claim here, no card here");
        check(aj.str("summary").find("on worker (offloaded") != std::string::npos, "the summary says where it runs");
        check(aj.str("memory_history_key").rfind("offload:worker:", 0) == 0, "the controller's memory history has its own key");
        Json st = o.status();
        const Json *ms = st.get("machines");
        check(st.get("cpu") && st.get("cpu")->i64("threads_used") == 1, "an offloaded run takes no thread here");
        check(ms && ms->a.size() == 1 && ms->a[0].i64("used") == 1 && ms->a[0].get("offload") && ms->a[0].get("offload")->flag("takes_jobs") &&
              ms->a[0].get("offload")->i64("running") == 1 && ms->a[0].i64("interactive_extra") == 1, "the status shows the machine's offloaded run");
        /* the slot is full for batch work; an interactive job has the extra place */
        int64_t b = o.submit(offspec({"env", "ORCH_MACHINE"}), err);
        int64_t c = o.submit(offspec({"env", "ORCH_MACHINE"}, "annotator"), err);
        check(wait_state(o, c, "succeeded", 30) && o.job_json(c, found).str("last_line") == "ORCH_MACHINE=worker",
              "the interactive job runs on the worker in the extra place, told its machine");
        check(o.state_of(b) == "queued" && o.job_json(b, found).str("reason").find("not offloaded (worker: slot worker_gpu is full)") != std::string::npos,
              "the batch job waits here (no thread) and says why the worker did not take it");
        check(wait_state(o, a, "succeeded", 30), "the first offloaded run ends");
        Json done = o.job_json(a, found);
        check(done.str("placed") == "worker" && std::fabs(done.get("resources")->num("mem_gb") - 2) < 1e-9, "an ended run keeps where it ran");
        check(wait_state(o, b, "succeeded", 30) && o.job_json(b, found).str("last_line") == "ORCH_MACHINE=worker", "the batch job then runs on the worker");
        /* an offloaded run that cannot reach the worker: exit 75 -> the machine is down, the job runs again here */
        o.kill(sleeper, err);
        int64_t u = o.submit(offspec({"unreachable"}), err);
        check(wait_state(o, u, "succeeded", 60), "an unreachable run is requeued and succeeds here");
        Json uj = o.job_json(u, found);
        const Json *ua = uj.get("attempts");
        check(uj.i64("attempt") == 2 && ua && ua->a.size() == 1 && ua->a[0].str("machine") == "worker" && ua->a[0].i64("exit_code") == 75 &&
              uj.str("placed").empty() && std::fabs(uj.get("resources")->num("mem_gb") - 3) < 1e-9 && uj.str("last_line") == "testchild unreachable: here",
              "the second attempt ran here with its own claim; the first is kept with its machine");
        st = o.status();
        ms = st.get("machines");
        const Json *of = ms && ms->a.size() == 1 ? ms->a[0].get("offload") : nullptr;
        check(of && !of->flag("takes_jobs") && !of->str("down_until").empty() && of->str("why_not").find("down until") == 0, "the worker is down for offloading");
        int64_t h = o.submit(offspec({"env", "ORCH_MACHINE"}, "annotator"), err);
        check(wait_state(o, h, "succeeded", 30) && o.job_json(h, found).str("last_line") == "ORCH_MACHINE=(unset)", "while it is down, offloaded jobs run here");
        /* the switch: on ends the down mark; off keeps every offloaded job here, and a restart keeps that */
        HttpRequest rq;
        rq.method = "POST";
        rq.path = "/api/machines/worker/offload";
        rq.body = "{\"enabled\": true, \"reason\": \"selftest\"}";
        HttpResponse r = o.handle(rq);
        Json rj;
        check(r.status == 200 && !json_parse(r.body, rj) && rj.flag("takes_jobs") && rj.flag("enabled") && !rj.get("down_until"),
              "on ends the down mark");
        rq.body = "{\"enabled\": false, \"reason\": \"maintenance\"}";
        r = o.handle(rq);
        check(r.status == 200 && !json_parse(r.body, rj) && !rj.flag("takes_jobs") && rj.str("why_not").find("switched off (maintenance)") != std::string::npos,
              "off says why");
        rq.path = "/api/machines/nosuch/offload";
        check(o.handle(rq).status == 404, "an unknown offload machine is refused");
        rq.path = "/api/machines/worker/offload";
        rq.body = "{\"enabled\": \"no\"}";
        check(o.handle(rq).status == 400, "enabled must be a boolean");
        int64_t k = o.submit(offspec({"env", "ORCH_MACHINE"}, "annotator"), err);
        check(wait_state(o, k, "succeeded", 30) && o.job_json(k, found).str("last_line") == "ORCH_MACHINE=(unset)", "switched off: here");
        /* step 0: a machine that does not answer its probes takes no offloaded job; answering again, it does. The status
         * shows its probe, and a waiting job of a kind that ran in both places shows both run times */
        std::string e3;
        check(o.set_offload("worker", true, "selftest", e3) == 0, "switched on again");
        MachineProbe bad;
        bad.error = "ssh exit 255";
        bad.at = now_seconds();
        bad.failures = 2;
        o.test_machine_probe("worker", bad);
        int64_t q = o.submit(offspec({"env", "ORCH_MACHINE"}, "annotator"), err);
        check(wait_state(o, q, "succeeded", 30) && o.job_json(q, found).str("last_line") == "ORCH_MACHINE=(unset)",
              "a machine not answering its probes: here");
        Json ps = o.status();
        const Json *pm = ps.get("machines");
        const Json *pof = pm && pm->a.size() == 1 ? pm->a[0].get("offload") : nullptr;
        const Json *ppr = pm && pm->a.size() == 1 ? pm->a[0].get("probe") : nullptr;
        check(pof && !pof->flag("takes_jobs") && pof->str("why_not").find("not answering its probe (2 in a row: ssh exit 255)") == 0 &&
              ppr && !ppr->flag("ok") && ppr->i64("failures") == 2, "the status shows the failing probe");
        MachineProbe good;
        good.ok = true;
        good.at = good.ok_at = now_seconds();
        good.gpu_free_gb = 200;
        good.gpu_total_gb = 248;
        good.load1 = 0.5;
        good.cores = 72;
        o.test_machine_probe("worker", good);
        int64_t r2 = o.submit(offspec({"env", "ORCH_MACHINE"}, "annotator"), err);
        check(wait_state(o, r2, "succeeded", 30) && o.job_json(r2, found).str("last_line") == "ORCH_MACHINE=worker",
              "answering again: offloaded again");
        Json hs = offspec({"exit", "0"}, "annotator");
        hs.set("hold", Json::boolean(true));
        int64_t held = o.submit(hs, err);
        double until = now_seconds() + 40;          /* the history is rebuilt with the memory refresh (at most 30 s) */
        Json est;
        while (now_seconds() < until) {
            o.tick();
            Json hj = o.job_json(held, found);
            if (const Json *e = hj.get("run_estimates")) if (e->get("here") && e->get("worker")) { est = *e; break; }
            sys_sleep(0.2);
        }
        check(est.get("here") && est.get("worker") && est.get("worker")->num("runs") >= 1 && est.get("here")->num("median_s") >= 0,
              "a waiting job shows its kind's run times here and on the worker");
        o.cancel(held, err);
        check(o.set_offload("worker", false, "maintenance", e3) == 0, "switched off again, for the restart below");
        o.flush_files(30);
    }
    {
        Orchestrator o2;                          /* a restart (or a handover) keeps the switch */
        if (o2.init(cfg, err) != 0) { std::fprintf(stderr, "  orch offload: FAIL re-init: %s\n", err.c_str()); return fails + 1; }
        Json st = o2.status();
        const Json *ms = st.get("machines");
        const Json *of = ms && ms->a.size() == 1 ? ms->a[0].get("offload") : nullptr;
        check(of && !of->flag("enabled") && of->str("off_reason") == "maintenance", "a restart keeps offloading switched off");
        std::string e2;
        check(o2.set_offload("worker", true, "", e2) == 0, "switched on again");
        o2.flush_files(30);
    }
    if (!fails) {
        std::error_code ec;
        std::filesystem::remove_all(std::filesystem::u8path(cfg.state_dir), ec);
    }
    std::fprintf(stderr, "  orch offload: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

/* portable jobs (2026-11-03, step 1 of the capacity plan: one runner, job code that never knows where it runs). The spec's
 * place block and its record; admission checks the worker's compiled tools directory and earlier refusals.
 * Live, with a stand-in runner (testchild runner): the runner gets an attempt file
 * with the job's command and files and a stop file of its own, an exit 76 keeps the job here for good without marking the
 * machine down, and a cancel stops the remote run through that stop file within the grace. */
static int place_selftest(const std::string &self_exe)
{
    int fails = 0;
    auto check = [&](bool ok, const char *why) { if (!ok) { std::fprintf(stderr, "  orch place: FAIL %s\n", why); fails++; } };
    RemoteMachine worker;
    worker.name = "worker"; worker.ssh = "worker"; worker.slot = "worker_gpu"; worker.arch = "aarch64"; worker.gpus = {"gpu0"};
    auto portable = [&](const std::vector<std::string> &args) {
        Json s = test_spec(self_exe, args, 3);
        s.get("resources")->set("gpu", Json::string("any"));
        s.set("mem_cap", Json::boolean(false));
        Json pl = Json::object();
        Json in = Json::array(), out = Json::array();
        in.push(Json::string("output/x/in.zarr"));
        out.push(Json::string("output/x/ink"));
        pl.set("inputs", in);
        pl.set("outputs", out);
        pl.set("exact", out);
        pl.set("python", Json::string("ink"));
        s.set("place", pl);
        return s;
    };
    {   /* the spec and the record */
        auto refused = [](const Json &s, const char *says) {
            Job j;
            const char *e = job_from_spec(s, j);
            return e && std::string(e).find(says) != std::string::npos;
        };
        Job j, back;
        check(!job_from_spec(portable({"exit", "0"}), j) && j.portable && j.place_inputs == std::vector<std::string>{"output/x/in.zarr"} &&
              j.place_outputs == std::vector<std::string>{"output/x/ink"} && j.place_exact == j.place_outputs && j.place_python == "ink",
              "a place block makes the job portable");
        j.id = 5;
        j.place_refused = {"worker"};
        j.placed_stop = "C:/s/5.1.stop";
        const char *e = job_from_json(job_to_json(j), back);
        check(!e && back.portable && back.place_inputs == j.place_inputs && back.place_python == "ink" &&
              back.place_refused == std::vector<std::string>{"worker"} && back.placed_stop == "C:/s/5.1.stop", "the record keeps it");
        Json s = portable({"exit", "0"});
        s.set("place", Json::string("x"));
        check(refused(s, "place is an object"), "place must be an object");
        s = portable({"exit", "0"});
        Json bad = Json::array();
        bad.push(Json::number(3));
        s.get("place")->set("inputs", bad);
        check(refused(s, "arrays of non-empty strings"), "place paths must be strings");
        s = portable({"exit", "0"});
        s.get("resources")->set("machine", Json::string("worker"));
        s.get("resources")->set("gpu", Json::string("none"));
        s.get("resources")->set("mem_gb", Json::number(0.25));
        s.set("mem_cap", Json::boolean(true));
        check(refused(s, "names its machine"), "a job pinned to a machine is not portable");
        Job plain;
        check(!job_from_spec(test_spec(self_exe, {"exit", "0"}), plain) && !plain.portable && !job_to_json(plain).get("place"),
              "a job without place is not portable and writes no place block");
    }
    {   /* admission */
        Config cfg;
        cfg.memory_reserve_gb = 10;
        cfg.cpu_fraction = 0.75;
        cfg.gpus = {{"pro6000", 0, 96, ""}};
        cfg.slots["worker_gpu"] = 2;
        cfg.offload_machines = {"worker"};
        cfg.machines.machines = {worker};
        Machine m;
        m.commit_free_gb = 110;
        m.commit_total_gb = 400;
        m.cores = 8;
        Job p;
        p.id = 1; p.mem_gb = 24; p.threads = 4; p.gpu = "any"; p.portable = true;
        auto dec = plan_admission({&p}, Usage(), m, cfg);
        check(dec[0].launch && dec[0].machine == "worker", "a portable job goes to the offload machine");
        Job nat = p;
        nat.place_engines = {"vc_render"};
        Usage busy;
        busy.gpus_busy["pro6000"] = true;
        busy.gpu_jobs["pro6000"] = {9};
        dec = plan_admission({&nat}, busy, m, cfg);
        check(!dec[0].launch && dec[0].reason.find("worker: no bin_dir configured") != std::string::npos,
              "native job waits when the worker lacks a tools directory and the local GPU is busy");
        cfg.machines.machines[0].bin_dir = "install/bin";
        dec = plan_admission({&nat}, busy, m, cfg);
        check(dec[0].launch && dec[0].machine == "worker", "native job can use the configured worker binaries");
        Job ref = p;
        ref.place_refused = {"worker"};
        dec = plan_admission({&ref}, Usage(), m, cfg);
        check(dec[0].launch && dec[0].machine.empty() && !dec[0].gpu.empty(), "a job its runner refused there runs here");
        /* step 2, placement by speed ("Speed, always."): both can start it now -- the shorter measured run wins, here only
         * by more than place_margin; a busy card here never makes it wait; without estimates the machine goes first */
        Job sp = p;
        sp.run_est_s = {{"", 50}, {"worker", 80}};
        dec = plan_admission({&sp}, Usage(), m, cfg);
        check(dec[0].launch && dec[0].machine.empty() && !dec[0].gpu.empty() && dec[0].placement == "here: about 50 s against 80 s on worker",
              "here is faster: here, and the placement says why");
        sp.run_est_s = {{"", 90}, {"worker", 80}};
        dec = plan_admission({&sp}, Usage(), m, cfg);
        check(dec[0].launch && dec[0].machine == "worker" && dec[0].placement == "worker: about 80 s there against 90 s here", "the worker is faster: there");
        sp.run_est_s = {{"", 75}, {"worker", 80}};
        dec = plan_admission({&sp}, Usage(), m, cfg);
        check(dec[0].launch && dec[0].machine == "worker", "here shorter by less than place_margin: the machine keeps it");
        sp.run_est_s = {{"", 20}, {"worker", 80}};
        dec = plan_admission({&sp}, busy, m, cfg);
        check(dec[0].launch && dec[0].machine == "worker", "here faster but its card busy: the worker now, never a wait");
        sp.run_est_s.clear();
        dec = plan_admission({&sp}, Usage(), m, cfg);
        check(dec[0].launch && dec[0].machine == "worker" && dec[0].placement.find("the first machine with room") != std::string::npos,
              "no run times: the machine first, as before");
        Usage full;
        full.slots["worker_gpu"] = 2;
        dec = plan_admission({&sp}, full, m, cfg);
        check(dec[0].launch && dec[0].machine.empty() && dec[0].placement.find("here: no machine took it (worker: slot worker_gpu is full)") == 0,
              "no room there: here, and the placement says why");
        /* the speed factors and the estimates of a kind that ran on one side only */
        std::map<std::string, std::map<std::string, std::vector<double>>> h;
        h["A"][""] = {10}; h["A"]["worker"] = {5};
        h["B"][""] = {20, 22, 18}; h["B"]["worker"] = {10};
        h["C"][""] = {40}; h["C"]["worker"] = {20};
        h["D"][""] = {30};
        h["E"]["worker"] = {8};
        std::map<std::string, double> f = machine_speed_factors(h, 3);
        check(f.size() == 1 && std::fabs(f["worker"] - 0.5) < 1e-9, "the worker's speed factor: the median ratio over 3 kinds");
        check(machine_speed_factors(h, 4).empty(), "too few kinds: no factor");
        std::map<std::string, double> eD = run_estimates_for(h, "D", {"worker"}, f), eE = run_estimates_for(h, "E", {"worker"}, f),
                                      eB = run_estimates_for(h, "B", {"worker"}, f), eX = run_estimates_for(h, "X", {"worker"}, f);
        check(std::fabs(eD[""] - 30) < 1e-9 && std::fabs(eD["worker"] - 15) < 1e-9 && std::fabs(eE["worker"] - 8) < 1e-9 &&
              std::fabs(eE[""] - 16) < 1e-9 && std::fabs(eB[""] - 20) < 1e-9 && std::fabs(eB["worker"] - 10) < 1e-9 && eX.empty(),
              "estimates: own medians, a missing side through the factor, an unknown kind none");
    }
    const std::string tmp = sys_temp_dir();
    Config cfg;
    cfg.state_dir = tmp + "orch_place_selftest_" + std::to_string(sys_pid());
    cfg.port = 0;
    cfg.memory_reserve_gb = 0.5;
    cfg.cores = 8;
    cfg.cpu_fraction = 0.75;
    cfg.gpus = {{"testcard", 0, 1, ""}};
    cfg.slots["worker_gpu"] = 2;
    cfg.offload_machines = {"worker"};
    cfg.offload_cancel_grace_s = 30;
    worker.bin_dir = "installed tools/bin";
    cfg.machines.machines = {worker};
    cfg.runner = {self_exe, "testchild", "runner"};
    std::string err;
    {
        Orchestrator o;
        if (o.init(cfg, err) != 0) { std::fprintf(stderr, "  orch place: FAIL init: %s\n", err.c_str()); return fails + 1; }
        bool found = false;
        /* placed: the runner runs, with an attempt file (the job's command and files) and a stop file */
        int64_t a = o.submit(portable({"exit", "0"}), err);
        check(wait_state(o, a, "succeeded", 30), "a placed portable job succeeds through its runner");
        Json aj = o.job_json(a, found);
        check(aj.str("placed") == "worker" && aj.str("last_line").find("testchild runner: ") == 0 &&
              aj.str("last_line").find("run on worker, stop file set") != std::string::npos, "the runner ran it, told its stop file");
        std::string text;
        Json at;
        check(store_read(cfg.state_dir + ORCH_SEP "attempts" ORCH_SEP + std::to_string(a) + ".1.json", text) && !json_parse(text, at) &&
              at.str("machine") == "worker" && at.str("bin_dir") == worker.bin_dir &&
              at.get("argv") && at.get("argv")->a.size() == 4 && at.get("place") &&
              at.get("place")->str("python") == "ink" && at.get("place")->get("inputs")->a.size() == 1,
              "the attempt file carries the command, inputs and worker's compiled tools directory");
        /* exit 76: here for good, the machine not marked down */
        int64_t r = o.submit(portable({"print_sleep", "refuse", "0"}), err);
        check(wait_state(o, r, "succeeded", 30), "a refused job runs here");
        Json rj = o.job_json(r, found);
        const Json *rr = rj.get("place_refused");
        check(rj.i64("attempt") == 2 && rj.str("placed").empty() && rr && rr->a.size() == 1 && rr->a[0].s == "worker" &&
              rj.str("last_line") == "refuse", "attempt 2 ran here; the record remembers the refusal");
        Json st = o.status();
        const Json *ms = st.get("machines");
        const Json *of = ms && ms->a.size() == 1 ? ms->a[0].get("offload") : nullptr;
        check(of && of->flag("takes_jobs"), "a refusal does not mark the machine down");
        /* a cancel stops the remote run through the stop file */
        int64_t w = o.submit(portable({"print_sleep", "wait", "0"}), err);
        check(wait_state(o, w, "running", 30), "the waiting runner runs");
        double t0 = now_seconds();
        while (now_seconds() - t0 < 30 && o.job_json(w, found).str("last_line").find("testchild runner:") != 0) { o.tick(); sys_sleep(0.1); }
        check(o.cancel(w, err) && o.state_of(w) == "stopping", "a cancel of a placed portable run asks it to stop first");
        check(wait_state(o, w, "cancelled", 30) && now_seconds() - t0 < 40 &&
              o.job_json(w, found).str("last_line") == "testchild runner: stopped by the stop file", "the runner stopped the remote run and the job ends cancelled");
        o.flush_files(30);
    }
    if (!fails) {
        std::error_code ec;
        std::filesystem::remove_all(std::filesystem::u8path(cfg.state_dir), ec);
    }
    std::fprintf(stderr, "  orch place: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

int core_selftest(const std::string &self_exe)
{
    return admission_selftest() + status_selftest() + lifecycle_selftest(self_exe) + recovery_selftest(self_exe) + memory_board_selftest(self_exe) +
           claim_selftest(self_exe) + resource_edit_selftest(self_exe) + machine_jobs_selftest(self_exe) + cpu_admission_selftest(self_exe) + records_selftest(self_exe) + cpu_autopilot_selftest(self_exe) + backfill_selftest() +
           tail_selftest(self_exe) + cards_selftest(self_exe) + after_ended_selftest(self_exe) + offload_selftest(self_exe) +
           place_selftest(self_exe);
}

}  // namespace orch
