#include "orch_cli.h"
#include "orch_core.h"
#include "orch_http.h"
#include "orch_json.h"
#include "orch_machine.h"
#include "orch_proc.h"
#include "orch_sys.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace orch {

static const char *kUsage =
    "orchestrator -- the ScrollFiesta workload orchestrator\n"
    "\n"
    "  orchestrator serve [config.json] [--paused]   run the service (default configs\\orchestrator\\orchestrator.json);\n"
    "      --paused: admit nothing until `resume`. After a reboot it holds admissions for the config's\n"
    "      recovery_hold_s anyway (resume ends the hold, pause makes it indefinite)\n"
    "\n"
    "client (ORCH_PORT, default 8790):\n"
    "  orchestrator ping | status | pause [reason] | resume\n"
    "  orchestrator offload <machine> on|off [reason]   offloading to a machine (on also ends a down mark)\n"
    "  orchestrator gpus                       each card: the jobs on it (and whether they have it open yet), its live\n"
    "      load from the driver, and the jobs waiting for it in admission order with their reasons\n"
    "  orchestrator jobs [state]               newest first\n"
    "  orchestrator show <id> | log <id> [bytes]\n"
    "  orchestrator submit <spec.json | ->     a job spec (see docs\\WORKSTATION.md)\n"
    "  orchestrator run [options] -- <command> [args...]\n"
    "      --name N --owner O --mem GB --threads T --gpu none|any|NAME --slot S --after ID[,ID...]\n"
    "      --after-ended ID[,ID...] (runs once those jobs have ENDED, whatever their outcome: a reconcile after a stage)\n"
    "      (--after and --after-ended take comma-separated job ids and may be repeated; the job waits for every one)\n"
    "      --priority P --tag T --cwd DIR --env K=V --stop-file PATH --timeout S\n"
    "      --watch \"TEXT=>note|stop|kill_ok|kill_fail\" --hold --no-mem-cap --on-reboot interrupt|requeue\n"
    "      --submit-key K --gpu-lock (the card is the job's alone: kept while it waits, no adoption onto it)\n"
    "      --preemptible (a lock job waiting for its card may stop it and requeue it under its id)\n"
    "      --machine M (configs\\machines.json: the command runs there; what runs here is its controller,\n"
    "      scripts\\orchestrator\\remote_job.py; M's slot is its limit, not this box's memory or threads; --mem <= 2)\n"
    "      --offload [--offload-mem GB] (it may run here OR on a configured SSH worker: its code reads\n"
    "      ORCH_MACHINE and does its work there -- scripts\\orchestrator\\offload.py; there it claims GB here, default 2)\n"
    "      --mem-auto --mem-key K --mem-tolerance minimal|low|intermediate --mem-min GB --mem-max GB\n"
    "      --mem remains the cold-start fallback; automatic sizing only changes queued jobs at admission\n"
    "  orchestrator adopt <pid> [--name N --owner O --mem GB --threads T --gpu G --slot S --stop-file P --log P]\n"
    "      claim memory/threads/GPU/slots for a running process it did not start; counts that process tree's\n"
    "      live commit; ends when it exits; never killed (cancel releases the claim); --log: its log file, followed\n"
    "      for \"[orch] ...\" status lines\n"
    "      run, submit and adopt send a submit_key (made up unless given) and retry with it when there is no reply,\n"
    "      the service is busy (503) or restarting: a retry returns the job the first try made, never a second one\n"
    "  orchestrator report [<id>] [--stage S] [--progress 0.4|40%|4/10] [text...]\n"
    "      say what a job is doing (shown on the dashboard); without an id: the job this process belongs to.\n"
    "      A job can also print lines \"[orch] stage <name>[: text]\", \"[orch] status <text>\",\n"
    "      \"[orch] progress <p>\" to its log\n"
    "  orchestrator handover [wait_s]           a live engine swap: the serving engine flushes every queued write,\n"
    "      refuses changes (503, clients retry) and exits; its jobs run on (scripts\\orchestrator\\swap_engine.ps1)\n"
    "  orchestrator cancel|kill|stop|hold|release <id>\n"
    "      kill: end it now -- a waiting job is cancelled, one it started is killed, an ADOPTED one has its process\n"
    "      and every child terminated (cancel only releases an adopted claim)\n"
    "  orchestrator requeue <id> [--after ID,ID|none] [--after-ended ID,ID|none] [--mem GB] [--threads T] [--priority P]\n"
    "      [--hold] [reason...]\n"
    "      run a job that ended (failed, lost, interrupted, cancelled, blocked) again under the same id: the run that\n"
    "      ended stays in its record, the log goes on, and the jobs blocked behind it wait again\n"
    "  orchestrator priority <id> <value>\n"
    "  orchestrator wait <id> [timeout_s]      exit 0 when it succeeded, 1 otherwise, 2 on timeout\n"
    "  orchestrator events [since] [wait_s]\n"
    "  orchestrator predict <spec.json | ->   preview memory sizing without submitting a job\n"
    "  orchestrator memory <id> <resources.json | ->   update a queued/held job's memory policy in place\n"
    "  orchestrator resources <id> <resources.json | ->   update queued/held GPU, lock, threads, slots or memory\n"
    "  orchestrator claim <id> <GB> [--by NAME] [reason...]\n"
    "      change a waiting or RUNNING job's memory claim now (a misbehaving job: one that holds a claim it does not\n"
    "      use, or uses more than it claimed). A waiting job's becomes its manual claim; a running job's lasts for its\n"
    "      run; a hard-capped job's cap moves with it, never below what it commits. Kept in the job's record\n"
    "  orchestrator board [--since N --to AGENT --author AGENT --topic T --thread N --job N --limit N --wait S]\n"
    "  orchestrator post --author AGENT [--to AGENT --topic T --reply-to N --job N --message-key K] <text...>\n"
    "      --file PATH|- reads message text verbatim (including newlines); messages are plain text, not commands\n"
    "  orchestrator selftest [store]          all checks, or just durable storage\n";

static uint16_t client_port()
{
    const char *p = std::getenv("ORCH_PORT");
    int v = p ? std::atoi(p) : 0;
    return (uint16_t)(v > 0 && v < 65536 ? v : 8790);
}

static int call(const std::string &method, const std::string &path, const std::string &body, std::string &out, int timeout_ms = 30000)
{
    int st = http_call(method, client_port(), path, body, out, timeout_ms);
    if (st == -1) std::fprintf(stderr, "orchestrator: no service on 127.0.0.1:%u (start it with `orchestrator serve`)\n", client_port());
    if (st == -2)
        std::fprintf(stderr, "orchestrator: 127.0.0.1:%u took the request but sent no reply in time; it may have acted on it -- "
                             "check (`orchestrator jobs`) before repeating it\n", client_port());
    return st;
}

/* a submit the client may repeat: the spec carries a submit_key (one is made up unless it has one), so a retry after
 * a reply that never came, a busy service (503) or a restart returns the job the first try made and never a second
 * one (2026-10-08: fl_sweep's plain retries made three copies of each job while the API was starved) */
static int submit_retrying(Json spec, std::string &out)
{
    if (spec.str("submit_key").empty()) {
        char key[96];
        std::snprintf(key, sizeof key, "cli-%lu-%llx", (unsigned long)sys_pid(), (unsigned long long)sys_ticks());
        spec.set("submit_key", Json::string(key));
    }
    std::string body = spec.dump();
    double end = now_seconds() + 180;
    for (int attempt = 1;; attempt++) {
        int st = http_call("POST", client_port(), "/api/jobs", body, out, 30000);
        if (st == 200 || st == 201 || (st >= 400 && st < 500)) return st;
        const char *why = st == -1 ? "no service" : st == -2 ? "no reply in time" : st == 503 ? "the service is busy" : "a server error";
        if (now_seconds() > end) {
            std::fprintf(stderr, "orchestrator: %s; gave up after %d tries (submit_key %s)\n", why, attempt, spec.str("submit_key").c_str());
            return st;
        }
        std::fprintf(stderr, "orchestrator: %s (%d); retrying with the same submit_key in 10 s\n", why, st);
        sys_sleep(10);
    }
}

static int print_reply(int st, const std::string &body)
{
    if (st < 0) return 3;
    Json j;
    if (!json_parse(body, j)) std::printf("%s\n", j.dump(true).c_str());
    else std::printf("%s\n", body.c_str());
    return st >= 200 && st < 300 ? 0 : 1;
}

static bool read_input(const std::string &path, std::string &text)
{
    text.clear();
    FILE *f = path == "-" ? stdin : sys_fopen(path, "rb");
    if (!f) return false;
    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, n);
    if (f != stdin) fclose(f);
    return true;
}

static int cmd_serve(const std::vector<std::string> &args)
{
    std::string path;
    bool paused = false;
    for (size_t i = 1; i < args.size(); i++) {
        if (args[i] == "--paused") paused = true;
        else if (path.empty()) path = args[i];
        else { std::fprintf(stderr, "orchestrator serve: unexpected argument %s\n", args[i].c_str()); return 2; }
    }
    if (path.empty()) {
        const char *env = std::getenv("ORCH_CONFIG");
        path = env ? env : "configs" ORCH_SEP "orchestrator" ORCH_SEP "orchestrator.json";
    }
#ifndef _WIN32
    signal(SIGPIPE, SIG_IGN);     /* a closed stderr pipe must not end the service; its jobs get the default back */
#endif
    Config cfg;
    if (const char *e = config_load(path, cfg)) { std::fprintf(stderr, "orchestrator: %s: %s\n", path.c_str(), e); return 2; }
    if (paused) cfg.start_paused = true;
    /* one orchestrator per state directory and per port, both claimed before a record is read or written: one started
     * by mistake (an autostart beside a running service) exits without touching the other one's state */
    void *dir_lock = nullptr;
    std::string err;
    if (claim_state_dir(cfg.state_dir, dir_lock, err)) { std::fprintf(stderr, "orchestrator: %s\n", err.c_str()); return 2; }
    HttpServer server;
    /* the state directory is ours, so a busy port is most likely the previous instance's closed connections in
     * TIME_WAIT (the server closes first; an exclusive bind waits them out, up to two minutes): wait, then give up */
    for (int k = 0; server.listen(cfg.port); k++) {
        if (k == 0) std::fprintf(stderr, "[orchestrator] 127.0.0.1:%u is in use; waiting for it (the previous instance's connections?)\n", cfg.port);
        if (k >= 90) {
            std::fprintf(stderr, "orchestrator: cannot listen on 127.0.0.1:%u (another orchestrator running?)\n", cfg.port);
            return 2;
        }
        sys_sleep(2);
    }
    Orchestrator o;
    if (o.init(cfg, err)) { std::fprintf(stderr, "orchestrator: %s\n", err.c_str()); return 2; }
    server.serve([&o](const HttpRequest &r) { return o.handle(r); });
    std::string cards;
    for (const Gpu &g : cfg.gpus) cards += (cards.empty() ? "" : ", ") + g.name + " (index " + std::to_string(g.index) + ")";
    std::fprintf(stderr, "[orchestrator] serving http://127.0.0.1:%u  state %s  reserve %.0f GB  cpu %.0f%%  %zu gpus  %zu slots\n",
                 cfg.port, cfg.state_dir.c_str(), cfg.memory_reserve_gb, cfg.cpu_fraction * 100, cfg.gpus.size(), cfg.slots.size());
    std::fprintf(stderr, "[orchestrator] cards from %s: %s\n", cfg.gpus_source.empty() ? "nowhere (no machine file, no gpus in the config)" : cfg.gpus_source.c_str(),
                 cards.empty() ? "none" : cards.c_str());
    if (cfg.machines_error.empty()) std::fprintf(stderr, "[orchestrator] %s\n", machines_summary(cfg.machines).c_str());
    else std::fprintf(stderr, "[orchestrator] WARNING: no other machines: %s (jobs naming a machine are refused)\n", cfg.machines_error.c_str());
    if (cfg.gpu_first_max_gb > 0)
        std::fprintf(stderr, "[orchestrator] an idle card first: its next job (<= %.0f GB, <= %d threads) before every job that is not a lock job\n",
                     cfg.gpu_first_max_gb, cfg.gpu_first_max_threads);
    if (cfg.gpu_sample_s > 0 && !cfg.gpus.empty()) {
        GpuLoad probe;
        gpu_load(cfg.gpus[0].uuid, cfg.gpus[0].index, probe);
        std::fprintf(stderr, "[orchestrator] the cards' live load every %.0f s from the driver: %s\n", cfg.gpu_sample_s,
                     probe.ok ? "NVML answers" : ("not available (" + probe.error + ")").c_str());
        o.start_gpu_sampler();
    }
    if (cfg.machine_probe_s > 0 && !cfg.machines.machines.empty()) {
        std::fprintf(stderr, "[orchestrator] the other machines probed over ssh every %.0f s (card memory, load); offloading skips "
                             "one after %d failed probes in a row%s\n", cfg.machine_probe_s, cfg.machine_probe_failures,
                     cfg.offload_min_gpu_free_gb > 0 ? (" or with less than " + std::to_string((int)cfg.offload_min_gpu_free_gb) +
                                                        " GB of its card memory free").c_str() : "");
        o.start_machine_prober();
    }
    o.run_forever();
    return 0;
}

/* A --after / --after-ended value: job ids, comma-separated (the flag may also be repeated). 2026-11-04: `run` read the
 * value with atof, which stops at the first comma, so `--after 32247,32249,...` made a job depend on 32247 ALONE (a gallery
 * job started while 62 of its 63 dependencies were still queued), and atof read a typo as job 0; `requeue` split the list
 * but also took any token through atof. Now every id must be a whole positive number (spaces around it allowed); an empty
 * id (a doubled or trailing comma) is refused, not skipped; "none" -- an empty list, requeue's "clear them" -- only where
 * allow_none. A repeated id is kept once. False with `err` set: the caller refuses before it submits anything. */
static bool cli_job_ids(const std::string &v, bool allow_none, std::vector<int64_t> &out, std::string &err)
{
    out.clear();
    if (allow_none && v == "none") return true;
    for (size_t pos = 0;;) {
        size_t comma = v.find(',', pos);
        std::string one = v.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        size_t b = one.find_first_not_of(" \t"), e = one.find_last_not_of(" \t");
        one = b == std::string::npos ? std::string() : one.substr(b, e - b + 1);
        if (one.empty()) { err = "an empty job id in '" + v + "'"; return false; }
        if (one.size() > 18 || one.find_first_not_of("0123456789") != std::string::npos) {
            err = "'" + one + "' is not a job id (whole positive numbers, comma-separated" + (allow_none ? ", or none)" : ")");
            return false;
        }
        int64_t id = std::strtoll(one.c_str(), nullptr, 10);
        if (id <= 0) { err = "job ids start at 1, not '" + one + "'"; return false; }
        bool seen = false;
        for (int64_t x : out) seen = seen || x == id;
        if (!seen) out.push_back(id);
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return true;
}

/* requeue <id> [--after ID,ID|none] [--after-ended ID,ID|none] [--mem GB] [--threads T] [--priority P] [--hold] [reason...]
 * -> the request body; 2 (and a message) for a bad option value. A repeated --after adds to the list. */
static int requeue_body(const std::vector<std::string> &args, Json &body)
{
    body = Json::object();
    std::string reason;
    bool have_after = false, have_ended = false;
    std::vector<int64_t> after, after_ended;
    for (size_t i = 2; i < args.size(); i++) {
        const std::string &a = args[i];
        auto need = [&]() -> std::string {
            if (i + 1 >= args.size()) { std::fprintf(stderr, "orchestrator requeue: %s needs a value\n", a.c_str()); std::exit(2); }
            return args[++i];
        };
        if (a == "--after" || a == "--after-ended") {
            std::vector<int64_t> ids;
            std::string err;
            if (!cli_job_ids(need(), true, ids, err)) {
                std::fprintf(stderr, "orchestrator requeue: %s: %s\n", a.c_str(), err.c_str());
                return 2;
            }
            std::vector<int64_t> &dst = a == "--after" ? after : after_ended;
            (a == "--after" ? have_after : have_ended) = true;
            for (int64_t id : ids) {
                bool seen = false;
                for (int64_t x : dst) seen = seen || x == id;
                if (!seen) dst.push_back(id);
            }
        } else if (a == "--mem") body.set("mem_gb", Json::number(std::atof(need().c_str())));
        else if (a == "--threads") body.set("threads", Json::number(std::atof(need().c_str())));
        else if (a == "--priority") body.set("priority", Json::number(std::atof(need().c_str())));
        else if (a == "--hold") body.set("hold", Json::boolean(true));
        else reason += (reason.empty() ? "" : " ") + a;
    }
    for (int k = 0; k < 2; k++) {                    /* given (even as none): replaces the job's list; absent: kept */
        if (!(k == 0 ? have_after : have_ended)) continue;
        Json list = Json::array();
        for (int64_t id : (k == 0 ? after : after_ended)) list.push(Json::number((double)id));
        body.set(k == 0 ? "after" : "after_ended", list);
    }
    if (!reason.empty()) body.set("reason", Json::string(reason));
    return 0;
}

static int cmd_requeue(const std::vector<std::string> &args)
{
    Json body;
    if (int rc = requeue_body(args, body)) return rc;
    std::string out;
    return print_reply(call("POST", "/api/jobs/" + args[1] + "/requeue", body.dump(), out), out);
}

/* run [options] -- <command> [args...] -> the job spec it submits; 2 (and a message) for a bad option. */
static int run_spec(const std::vector<std::string> &args, Json &s)
{
    s = Json::object();
    Json res = Json::object(), env = Json::object(), argv = Json::array();
    Json slots = Json::array(), after = Json::array(), after_ended = Json::array(), tags = Json::array(), watch = Json::array();
    std::vector<int64_t> after_ids, ended_ids;
    size_t i = 1;
    auto need = [&](const char *opt) -> std::string {
        if (i + 1 >= args.size()) { std::fprintf(stderr, "orchestrator run: %s needs a value\n", opt); std::exit(2); }
        return args[++i];
    };
    for (; i < args.size(); i++) {
        const std::string &a = args[i];
        if (a == "--") { i++; break; }
        if (a == "--name") s.set("name", Json::string(need("--name")));
        else if (a == "--owner") s.set("owner", Json::string(need("--owner")));
        else if (a == "--mem") res.set("mem_gb", Json::number(std::atof(need("--mem").c_str())));
        else if (a == "--mem-auto") res.set("mem_mode", Json::string("auto"));
        else if (a == "--mem-key") res.set("mem_key", Json::string(need("--mem-key")));
        else if (a == "--mem-tolerance") res.set("mem_tolerance", Json::string(need("--mem-tolerance")));
        else if (a == "--mem-min") res.set("mem_min_gb", Json::number(std::atof(need("--mem-min").c_str())));
        else if (a == "--mem-max") res.set("mem_max_gb", Json::number(std::atof(need("--mem-max").c_str())));
        else if (a == "--threads") res.set("threads", Json::number(std::atof(need("--threads").c_str())));
        else if (a == "--gpu") res.set("gpu", Json::string(need("--gpu")));
        else if (a == "--gpu-lock") res.set("gpu_lock", Json::boolean(true));
        else if (a == "--machine") res.set("machine", Json::string(need("--machine")));
        else if (a == "--offload") res.set("offload", Json::boolean(true));
        else if (a == "--offload-mem") res.set("offload_mem_gb", Json::number(std::atof(need("--offload-mem").c_str())));
        else if (a == "--preemptible") s.set("preemptible", Json::boolean(true));
        else if (a == "--slot") slots.push(Json::string(need("--slot")));
        else if (a == "--after" || a == "--after-ended") {
            std::vector<int64_t> ids;
            std::string err;
            if (!cli_job_ids(need(a.c_str()), false, ids, err)) {
                std::fprintf(stderr, "orchestrator run: %s: %s\n", a.c_str(), err.c_str());
                return 2;
            }
            std::vector<int64_t> &dst = a == "--after" ? after_ids : ended_ids;
            for (int64_t id : ids) {
                bool seen = false;
                for (int64_t x : dst) seen = seen || x == id;
                if (!seen) dst.push_back(id);
            }
        }
        else if (a == "--priority") s.set("priority", Json::number(std::atof(need("--priority").c_str())));
        else if (a == "--tag") tags.push(Json::string(need("--tag")));
        else if (a == "--cwd") s.set("cwd", Json::string(need("--cwd")));
        else if (a == "--stop-file") s.set("stop_file", Json::string(need("--stop-file")));
        else if (a == "--timeout") s.set("timeout_s", Json::number(std::atof(need("--timeout").c_str())));
        else if (a == "--pid") s.set("pid", Json::number(std::atof(need("--pid").c_str())));
        else if (a == "--log") s.set("log", Json::string(need("--log")));
        else if (a == "--hold") s.set("hold", Json::boolean(true));
        else if (a == "--no-mem-cap") s.set("mem_cap", Json::boolean(false));
        else if (a == "--on-reboot") s.set("on_reboot", Json::string(need("--on-reboot")));
        else if (a == "--submit-key") s.set("submit_key", Json::string(need("--submit-key")));
        else if (a == "--env") {
            std::string kv = need("--env");
            size_t eq = kv.find('=');
            if (eq == std::string::npos) { std::fprintf(stderr, "orchestrator run: --env wants K=V\n"); return 2; }
            env.set(kv.substr(0, eq), Json::string(kv.substr(eq + 1)));
        } else if (a == "--watch") {
            std::string w = need("--watch");
            size_t arrow = w.rfind("=>");
            Json x = Json::object();
            x.set("contains", Json::string(arrow == std::string::npos ? w : w.substr(0, arrow)));
            x.set("action", Json::string(arrow == std::string::npos ? "note" : w.substr(arrow + 2)));
            watch.push(x);
        } else { std::fprintf(stderr, "orchestrator run: unknown option %s\n", a.c_str()); return 2; }
    }
    for (; i < args.size(); i++) argv.push(Json::string(args[i]));
    if (argv.a.empty() && !s.get("pid")) { std::fprintf(stderr, "orchestrator run: no command after -- (or --pid to adopt a running process)\n"); return 2; }
    if (!argv.a.empty()) s.set("argv", argv);
    res.set("slots", slots);
    s.set("resources", res);
    if (!env.o.empty()) s.set("env", env);
    for (int64_t id : after_ids) after.push(Json::number((double)id));
    for (int64_t id : ended_ids) after_ended.push(Json::number((double)id));
    if (!after.a.empty()) s.set("after", after);
    if (!after_ended.a.empty()) s.set("after_ended", after_ended);
    if (!tags.a.empty()) s.set("tags", tags);
    if (!watch.a.empty()) s.set("watch", watch);
    if (!s.get("owner")) {
        const char *who = std::getenv("ORCH_OWNER");
        s.set("owner", Json::string(who ? who : "cli"));
    }
    return 0;
}

static int cmd_run(const std::vector<std::string> &args)
{
    Json s;
    if (int rc = run_spec(args, s)) return rc;
    std::string out;
    return print_reply(submit_retrying(s, out), out);
}

/* The client's option parsing, without a service: run's and requeue's dependency lists. */
static int cli_selftest()
{
    int fails = 0;
    auto check = [&](bool ok, const char *what) {
        if (!ok) { fails++; std::fprintf(stderr, "cli selftest FAIL: %s\n", what); }
    };
    std::vector<int64_t> ids;
    std::string err;
    auto ids_are = [&](const std::string &v, bool none, std::vector<int64_t> want) {
        err.clear();
        return cli_job_ids(v, none, ids, err) && ids == want && err.empty();
    };
    auto refused = [&](const std::string &v, bool none) { err.clear(); return !cli_job_ids(v, none, ids, err) && !err.empty(); };
    check(ids_are("32247", false, {32247}), "one id");
    check(ids_are("32247,32249,32251", false, {32247, 32249, 32251}), "a comma list keeps every id (11-04: only the first)");
    check(ids_are(" 5 , 6 ", false, {5, 6}), "spaces around ids");
    check(ids_are("7,7,8", false, {7, 8}), "a repeated id once");
    check(ids_are("007", false, {7}), "leading zeros");
    check(ids_are("none", true, {}), "none clears where allowed");
    check(refused("none", false), "none refused for run");
    check(refused("", false), "empty");
    check(refused("1,,2", false), "doubled comma");
    check(refused("1,", false), "trailing comma");
    check(refused("abc", false), "a word (atof read it as job 0)");
    check(refused("12x", false), "trailing junk (atof read 12)");
    check(refused("1.5", false), "a fraction");
    check(refused("-3", false), "negative");
    check(refused("0", false), "job 0");
    check(refused("99999999999999999999", false), "too long");
    /* run: the spec it would submit */
    Json s;
    int rc = run_spec({"run", "--name", "t", "--after", "11,12", "--after", "13", "--after", "12", "--after-ended", "21, 22",
                       "--", "cmd", "--after", "x"}, s);
    const Json *a = s.get("after"), *e = s.get("after_ended"), *argv = s.get("argv");
    check(rc == 0 && a && a->a.size() == 3 && a->a[0].n == 11 && a->a[1].n == 12 && a->a[2].n == 13,
          "run --after 11,12 --after 13 --after 12 -> after [11, 12, 13]");
    check(e && e->a.size() == 2 && e->a[0].n == 21 && e->a[1].n == 22, "run --after-ended '21, 22' -> [21, 22]");
    check(argv && argv->a.size() == 3 && argv->a[1].s == "--after" && argv->a[2].s == "x", "options after -- belong to the command");
    rc = run_spec({"run", "--after", "5,abc", "--", "cmd"}, s);
    check(rc == 2, "run refuses a bad id before submitting");
    rc = run_spec({"run", "--", "cmd"}, s);
    check(rc == 0 && !s.get("after") && !s.get("after_ended"), "no dependencies: none in the spec");
    /* requeue: given lists replace the job's, none clears, absent keeps */
    Json b;
    rc = requeue_body({"requeue", "9", "--after", "1,2", "--after", "3", "--mem", "36", "why", "not"}, b);
    const Json *ba = b.get("after");
    check(rc == 0 && ba && ba->a.size() == 3 && ba->a[2].n == 3 && !b.get("after_ended") && b.get("reason") &&
          b.get("reason")->s == "why not", "requeue --after 1,2 --after 3 -> [1, 2, 3], reason kept");
    rc = requeue_body({"requeue", "9", "--after-ended", "none"}, b);
    check(rc == 0 && b.get("after_ended") && b.get("after_ended")->a.empty() && !b.get("after"), "requeue none -> []");
    rc = requeue_body({"requeue", "9", "--after", "4,x"}, b);
    check(rc == 2, "requeue refuses a bad id");
    if (fails) std::fprintf(stderr, "  orch_cli selftest: %d failure(s)\n", fails);
    else std::fprintf(stderr, "  orch_cli selftest: ok\n");
    return fails;
}

/* report [<id>] [--stage S] [--progress P] [text...]: without an id, for the running job whose process tree holds
 * this process (the caller's job) */
static int cmd_report(const std::vector<std::string> &args)
{
    Json body = Json::object();
    std::string id, text;
    for (size_t i = 1; i < args.size(); i++) {
        const std::string &a = args[i];
        if (a == "--stage" && i + 1 < args.size()) body.set("stage", Json::string(args[++i]));
        else if (a == "--progress" && i + 1 < args.size()) body.set("progress", Json::string(args[++i]));
        else if (i == 1 && !a.empty() && a.find_first_not_of("0123456789") == std::string::npos) id = a;
        else text += (text.empty() ? "" : " ") + a;
    }
    if (!text.empty()) body.set("text", Json::string(text));
    std::string out;
    if (!id.empty()) return print_reply(call("POST", "/api/jobs/" + id + "/report", body.dump(), out), out);
    body.set("pid", Json::number((double)sys_pid()));
    return print_reply(call("POST", "/api/report", body.dump(), out), out);
}

static int cmd_wait(int64_t id, double timeout_s)
{
    double end = now_seconds() + (timeout_s > 0 ? timeout_s : 1e18);
    double unreachable_since = 0;
    int64_t seq = 0;
    for (;;) {
        std::string out;
        int st = http_call("GET", client_port(), "/api/jobs/" + std::to_string(id), "", out, 30000);
        if (st < 0 || st == 503) {
            /* a restarting or stalled service: a read is safe to repeat; give up only when it stays away */
            if (!unreachable_since) unreachable_since = now_seconds();
            if (now_seconds() - unreachable_since > 180 || now_seconds() > end) {
                std::fprintf(stderr, "orchestrator wait: %s on 127.0.0.1:%u for %.0f s\n", st == -1 ? "no service" : st == -2 ? "no reply" : "busy",
                             client_port(), now_seconds() - unreachable_since);
                return 3;
            }
            sys_sleep(5);
            continue;
        }
        unreachable_since = 0;
        Json j;
        if (st != 200 || json_parse(out, j)) { std::fprintf(stderr, "orchestrator wait: %s\n", out.c_str()); return 1; }
        std::string state = j.str("state");
        if (state == "succeeded") { std::printf("%lld succeeded\n", (long long)id); return 0; }
        if (state_ended(state)) {
            std::printf("%lld %s: %s\n", (long long)id, state.c_str(), j.str("reason").c_str());
            if (state_undecided(state)) std::printf("  requeue it (orchestrator requeue %lld) or cancel it\n", (long long)id);
            return 1;
        }
        if (now_seconds() > end) { std::printf("%lld still %s\n", (long long)id, state.c_str()); return 2; }
        std::string ev;
        if (call("GET", "/api/events?since=" + std::to_string(seq) + "&wait=20", "", ev, 30000) == 200) {
            Json e;
            if (!json_parse(ev, e)) seq = e.i64("seq", seq);
        }
    }
}

static int testchild(const std::vector<std::string> &args)
{
    std::string mode = args.size() > 1 ? args[1] : "";
    std::string arg = args.size() > 2 ? args[2] : "";
    if (mode == "exit") { std::printf("testchild exit %s\n", arg.c_str()); std::fflush(stdout); return std::atoi(arg.c_str()); }
    if (mode == "env") { const char *v = std::getenv(arg.c_str()); std::printf("%s=%s\n", arg.c_str(), v ? v : "(unset)"); return 0; }
    if (mode == "sleep") { sys_sleep(std::atof(arg.c_str())); return 0; }
    if (mode == "runner") {                          /* runner <attempt.json>: stands in for offload.py exec (the step 1 selftest) */
        std::string text;
        Json a;
        if (!store_read(arg, text) || json_parse(text, a)) { std::printf("testchild runner: no attempt file %s\n", arg.c_str()); return 2; }
        const Json *argv = a.get("argv");
        std::string what = "run";                    /* a word in the job's command says what the runner does */
        if (argv) for (const Json &x : argv->a) if (x.s == "refuse" || x.s == "unreachable" || x.s == "wait") what = x.s;
        const char *stop = std::getenv("ORCH_STOP_FILE");
        std::printf("testchild runner: %s %s on %s, stop file %s\n", a.str("name").c_str(), what.c_str(), a.str("machine").c_str(),
                    stop ? "set" : "(unset)");
        std::fflush(stdout);
        if (what == "refuse") return 76;
        if (what == "unreachable") return 75;
        if (what == "wait") {                        /* until the orchestrator asks it to stop (a cancel), as the runner would */
            double end = now_seconds() + 60;
            while (now_seconds() < end && !(stop && sys_exists(stop))) sys_sleep(0.1);
            std::printf("testchild runner: %s\n", stop && sys_exists(stop) ? "stopped by the stop file" : "no stop file");
            std::fflush(stdout);
            return 143;
        }
        return 0;
    }
    if (mode == "unreachable") {                     /* an offloaded run whose machine cannot be reached: exit 75 there, 0 here */
        const char *m = std::getenv("ORCH_MACHINE");
        std::printf("testchild unreachable: %s\n", m && *m ? m : "here");
        std::fflush(stdout);
        return m && *m ? 75 : 0;
    }
    if (mode == "spawn") {                           /* spawn <seconds>: starts `testchild sleep <seconds>`, exits 0 at once */
        ProcChild c;
        if (proc_child_start({sys_self_exe(), "testchild", "sleep", arg}, "", c)) return 3;
        std::printf("testchild spawn: pid %u\n", c.pid);
        std::fflush(stdout);
        proc_child_close(c);
        return 0;
    }
    if (mode == "once") {                            /* once <flag file>: exit 3 the first time (making the file), 0 after */
        if (sys_exists(arg)) { std::printf("testchild once: again\n"); return 0; }
        FILE *f = sys_fopen(arg, "wb");
        if (f) std::fclose(f);
        std::printf("testchild once: first\n");
        std::fflush(stdout);
        return 3;
    }
    if (mode == "print_sleep") {
        std::printf("%s\n", arg.c_str());
        std::fflush(stdout);
        sys_sleep(std::atof(args.size() > 3 ? args[3].c_str() : "0"));
        return 0;
    }
    if (mode == "lines") {                           /* lines <ms> <line>...: each line, then a pause */
        for (size_t k = 3; k < args.size(); k++) {
            std::printf("%s\n", args[k].c_str());
            std::fflush(stdout);
            sys_sleep(std::atoi(arg.c_str()) / 1000.0);
        }
        return 0;
    }
    if (mode == "hold") {                            /* hold <MB> <seconds>: commit and touch, wait, exit 0 */
        size_t mb = (size_t)std::atoll(arg.c_str());
        char *p = (char *)std::malloc(mb << 20);
        if (!p) return 3;
        for (size_t k = 0; k < (mb << 20); k += 4096) p[k] = 1;
        sys_sleep(std::atof(args.size() > 3 ? args[3].c_str() : "1"));
        std::free(p);
        return 0;
    }
    if (mode == "alloc") {
        size_t mb = (size_t)std::atoll(arg.c_str());
        char *p = (char *)std::malloc(mb << 20);
        if (!p) { std::printf("allocation failed (%zu MB)\n", mb); std::fflush(stdout); return 3; }
        for (size_t k = 0; k < (mb << 20); k += 4096) p[k] = 1;
        std::printf("allocated %zu MB\n", mb);
        std::free(p);
        return 0;
    }
    std::fprintf(stderr, "testchild: unknown mode\n");
    return 64;
}

static int cmd_board(const std::vector<std::string> &args)
{
    std::string path = "/api/board?", out;
    if (args[0] == "board") {
        for (size_t i = 1; i < args.size(); i++) {
            std::string k = args[i];
            if (k != "--since" && k != "--to" && k != "--author" && k != "--topic" && k != "--thread" &&
                k != "--job" && k != "--limit" && k != "--wait") { std::fprintf(stderr, "unknown board option: %s\n", k.c_str()); return 2; }
            if (++i == args.size()) { std::fprintf(stderr, "%s needs a value\n", k.c_str()); return 2; }
            path += k.substr(2) + "=" + url_encode(args[i]) + "&";
        }
        return print_reply(call("GET", path, "", out, 70000), out);
    }
    Json body = Json::object();
    std::string text, file;
    for (size_t i = 1; i < args.size(); i++) {
        const std::string &k = args[i];
        if (k == "--author" || k == "--to" || k == "--topic" || k == "--reply-to" || k == "--job" || k == "--message-key" || k == "--file") {
            if (++i == args.size()) { std::fprintf(stderr, "%s needs a value\n", k.c_str()); return 2; }
            std::string field = k.substr(2);
            if (k == "--file") file = args[i];
            else if (k == "--reply-to" || k == "--job") body.set(k == "--reply-to" ? "reply_to" : "job", Json::number(std::atof(args[i].c_str())));
            else body.set(k == "--message-key" ? "message_key" : field, Json::string(args[i]));
        } else if (k == "--") {
            while (++i < args.size()) text += (text.empty() ? "" : " ") + args[i];
        } else if (k.compare(0, 2, "--") == 0) { std::fprintf(stderr, "unknown post option: %s\n", k.c_str()); return 2; }
        else text += (text.empty() ? "" : " ") + k;
    }
    if (!file.empty()) {
        if (!text.empty() || !read_input(file, text)) { std::fprintf(stderr, "post: use either message text or a readable --file\n"); return 2; }
    }
    body.set("text", Json::string(text));
    if (!body.get("author")) {
        const char *who = std::getenv("ORCH_OWNER");
        if (who) body.set("author", Json::string(who));
    }
    if (!body.get("message_key")) {
        body.set("message_key", Json::string("board-" + std::to_string(sys_pid()) + "-" + std::to_string(sys_ticks())));
    }
    double until = now_seconds() + 180;
    for (;;) {
        int st = http_call("POST", client_port(), "/api/board", body.dump(), out, 30000);
        if ((st >= 200 && st < 500) || now_seconds() >= until) return print_reply(st, out);
        std::fprintf(stderr, "post: no reply or service busy; retrying message_key %s\n", body.str("message_key").c_str());
        sys_sleep(10);
    }
}

/* gpus (2026-10-16; the user: "Why do we have jobs waiting for the pro6000 when I can't figure out what's running on the
 * pro6000?"): per card the jobs on it, its live load, and who waits for it -- /api/status gpus[] in words */
static int cmd_gpus()
{
    std::string out;
    int st = call("GET", "/api/status", "", out);
    Json s;
    if (st != 200 || json_parse(out, s) || !s.get("gpus")) return print_reply(st, out);
    for (const Json &g : s.get("gpus")->a) {
        std::string head = g.str("name") + " (index " + std::to_string(g.i64("index")) + "): " + (g.flag("busy") ? "busy" : "free");
        if (g.get("locked_by")) head += ", locked by job " + std::to_string(g.i64("locked_by"));
        if (g.get("reserved_for")) head += ", kept for the waiting lock job " + std::to_string(g.i64("reserved_for"));
        if (const Json *c = g.get("card")) {
            char buf[160];
            if (c->flag("ok"))
                std::snprintf(buf, sizeof buf, "; card %.0f%%, %.1f / %.1f GB (%.0f s ago)", c->num("util_pct"), c->num("mem_used_gb"),
                              c->num("mem_total_gb"), c->num("age_s"));
            else std::snprintf(buf, sizeof buf, "; card load unknown (%s)", c->str("error").c_str());
            head += buf;
        }
        std::printf("%s\n", head.c_str());
        if (const Json *on = g.get("jobs"))
            for (const Json &j : on->a) {
                const Json *oc = j.get("on_card");
                std::string card = !oc || oc->type != Json::Bool ? "" : oc->b ? ", on the card" : ", NOT on the card yet";
                std::printf("  on it: job %lld (%s, priority %lld, since %s%s): %s\n", (long long)j.i64("id"), j.str("owner").c_str(),
                            (long long)j.i64("priority"), j.str("started").c_str(), card.c_str(), j.str("name").c_str());
            }
        if (const Json *w = g.get("waiting")) {
            if (g.i64("waiting_count") > 0) std::printf("  waiting for it: %lld\n", (long long)g.i64("waiting_count"));
            for (const Json &q : w->a)
                std::printf("    %lld  p%lld%s  %s -- %s\n", (long long)q.i64("id"), (long long)q.i64("priority"),
                            q.flag("next") ? "  NEXT" : "", q.str("name").c_str(), q.str("reason").c_str());
        }
    }
    return 0;
}

int cli_main(const std::vector<std::string> &args, const std::wstring &raw_shim_command)
{
    if (args.empty() || args[0] == "help" || args[0] == "--help" || args[0] == "-h") { std::fputs(kUsage, stdout); return args.empty() ? 2 : 0; }
    const std::string &c = args[0];
    if (c == "shim") {
        if (args.size() < 3) return 64;
#ifdef _WIN32
        return proc_shim_main(args[1], raw_shim_command);
#else
        (void)raw_shim_command;
        return proc_shim_main(args);
#endif
    }
    if (c == "testchild") return testchild(args);
    if (c == "serve") return cmd_serve(args);
    if (c == "selftest") {
        if (args.size() == 2 && args[1] == "store") return store_selftest() ? 1 : 0;
        if (args.size() > 1) { std::fprintf(stderr, "selftest: expected no argument or store\n"); return 2; }
        std::string self = sys_self_exe();
        int fails = cli_selftest() + json_selftest() + http_selftest() + sys_selftest() + store_selftest() + machine_selftest() +
                    memory_selftest() + config_selftest() + proc_selftest(self) + core_selftest(self);
        std::fprintf(stderr, "orchestrator selftest: %d failure(s)\n", fails);
        return fails ? 1 : 0;
    }
    std::string out;
    if (c == "board" || c == "post") return cmd_board(args);
    if (c == "memory" || c == "resources") {
        std::string text;
        if (args.size() != 3 || !read_input(args[2], text)) { std::fprintf(stderr, "%s: provide a job id and resource fields as JSON\n", c.c_str()); return 2; }
        return print_reply(call("POST", "/api/jobs/" + args[1] + "/" + c, text, out), out);
    }
    if (c == "claim") {                              /* claim <id> <GB> [--by NAME] [reason...] */
        char *end = nullptr;
        double gb = args.size() >= 3 ? std::strtod(args[2].c_str(), &end) : 0;
        if (args.size() < 3 || std::atoll(args[1].c_str()) <= 0 || !end || *end || !(gb > 0)) {
            std::fprintf(stderr, "claim: orchestrator claim <id> <GB> [--by NAME] [reason...]\n");
            return 2;
        }
        Json body = Json::object();
        body.set("mem_gb", Json::number(gb));
        std::string by = "cli", why;
        for (size_t i = 3; i < args.size(); i++) {
            if (args[i] == "--by" && i + 1 < args.size()) { by = args[++i]; continue; }
            why += (why.empty() ? "" : " ") + args[i];
        }
        body.set("by", Json::string(by));
        if (!why.empty()) body.set("reason", Json::string(why));
        return print_reply(call("POST", "/api/jobs/" + args[1] + "/claim", body.dump(), out), out);
    }
    if (c == "predict") {
        std::string text;
        if (args.size() != 2 || !read_input(args[1], text)) { std::fprintf(stderr, "predict: cannot read the spec\n"); return 2; }
        return print_reply(call("POST", "/api/memory/predict", text, out), out);
    }
    if (c == "ping") return print_reply(call("GET", "/api/ping", "", out), out);
    if (c == "status") return print_reply(call("GET", "/api/status", "", out), out);
    if (c == "gpus") return cmd_gpus();
    if (c == "handover") return print_reply(call("POST", "/api/handover?wait_s=" + (args.size() > 1 ? args[1] : std::string("120")), "", out), out);
    if (c == "offload" && args.size() >= 3 && (args[2] == "on" || args[2] == "off")) {
        std::string why;
        for (size_t i = 3; i < args.size(); i++) why += (why.empty() ? "" : " ") + args[i];
        Json body = Json::object();
        body.set("enabled", Json::boolean(args[2] == "on"));
        body.set("reason", Json::string(why));
        return print_reply(call("POST", "/api/machines/" + url_encode(args[1]) + "/offload", body.dump(), out), out);
    }
    if (c == "pause" || c == "resume") {
        std::string why;
        for (size_t i = 1; i < args.size(); i++) why += (why.empty() ? "" : " ") + args[i];
        return print_reply(call("POST", "/api/" + c + (why.empty() ? std::string() : "?reason=" + url_encode(why)), "", out), out);
    }
    if (c == "jobs") return print_reply(call("GET", "/api/jobs" + (args.size() > 1 ? "?state=" + url_encode(args[1]) : std::string()), "", out), out);
    if (c == "events") {
        std::string q = "/api/events?since=" + (args.size() > 1 ? args[1] : std::string("0")) + "&wait=" + (args.size() > 2 ? args[2] : std::string("0"));
        return print_reply(call("GET", q, "", out, 70000), out);
    }
    if (c == "submit") {
        std::string text;
        if (args.size() < 2 || !read_input(args[1], text)) { std::fprintf(stderr, "orchestrator submit: cannot read the spec\n"); return 2; }
        Json spec;
        if (const char *e = json_parse(text, spec)) { std::fprintf(stderr, "orchestrator submit: the spec is not JSON (%s)\n", e); return 2; }
        return print_reply(submit_retrying(spec, out), out);
    }
    if (c == "requeue" && args.size() >= 2) return cmd_requeue(args);
    if (c == "run") return cmd_run(args);
    if (c == "report") return cmd_report(args);
    if (c == "adopt" && args.size() >= 2) {          /* adopt <pid> [run options]: a claim on a process it did not start */
        std::vector<std::string> as{"run", "--pid", args[1]};
        as.insert(as.end(), args.begin() + 2, args.end());
        return cmd_run(as);
    }
    if (args.size() >= 2) {
        std::string id = args[1];
        if (c == "show") return print_reply(call("GET", "/api/jobs/" + id, "", out), out);
        if (c == "log") {
            int st = call("GET", "/api/jobs/" + id + "/log?bytes=" + (args.size() > 2 ? args[2] : std::string("65536")), "", out);
            if (st < 0) return 3;
            std::fwrite(out.data(), 1, out.size(), stdout);
            return st == 200 ? 0 : 1;
        }
        if (c == "cancel" || c == "kill" || c == "stop" || c == "hold" || c == "release")
            return print_reply(call("POST", "/api/jobs/" + id + "/" + c, "", out), out);
        if (c == "priority" && args.size() >= 3) return print_reply(call("POST", "/api/jobs/" + id + "/priority?value=" + args[2], "", out), out);
        if (c == "wait") return cmd_wait(std::atoll(id.c_str()), args.size() > 2 ? std::atof(args[2].c_str()) : 0);
    }
    std::fputs(kUsage, stderr);
    return 2;
}

}  // namespace orch
