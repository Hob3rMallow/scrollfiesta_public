/* orch_machine.cpp -- the machine file (orch_machine.h). Reads with the standard library only, so the two GUI tools
 * and the orchestrator share it without sharing their file layers. */
#include "orch_machine.h"
#include "orch_json.h"
#include "orch_sys.h"                /* ORCH_SEP only: the GUIs link this file without orch_sys.cpp */

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#ifdef _WIN32
#include <direct.h>
#include <process.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace orch {

/* the selftest's scratch folder */
#ifdef _WIN32
static int make_dir(const std::string &p) { return _mkdir(p.c_str()); }
static int remove_dir(const std::string &p) { return _rmdir(p.c_str()); }
static long long this_pid() { return (long long)_getpid(); }
static const char *temp_dir() { return std::getenv("TEMP"); }
#else
static int make_dir(const std::string &p) { return mkdir(p.c_str(), 0777); }
static int remove_dir(const std::string &p) { return rmdir(p.c_str()); }
static long long this_pid() { return (long long)getpid(); }
static const char *temp_dir() { const char *t = std::getenv("TMPDIR"); return t && *t ? t : "/tmp"; }
#endif

static const char *kMachineFiles[] = {"machine.local.json", "machine.json"};

static bool read_text(const std::string &path, std::string &out)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

const MachineGpu *machine_gpu(const MachineFile &m, const std::string &name)
{
    for (const MachineGpu &g : m.gpus) if (g.name == name) return &g;
    return nullptr;
}

int machine_parse(const std::string &text, MachineFile &m, std::string &err)
{
    Json j;
    if (const char *e = json_parse(text, j)) { err = e; return -1; }
    if (j.type != Json::Object) { err = "the machine file is not a JSON object"; return -1; }
    m.gpus.clear();
    m.roles.clear();
    if (const Json *g = j.get("gpus")) {
        if (g->type != Json::Array) { err = "gpus must be an array of cards"; return -1; }
        for (const Json &x : g->a) {
            if (x.type != Json::Object) { err = "every entry of gpus must be an object"; return -1; }
            MachineGpu gpu;
            gpu.name = x.str("name");
            if (gpu.name.empty() || gpu.name == "any" || gpu.name == "none") { err = "every card needs a name other than any / none"; return -1; }
            if (machine_gpu(m, gpu.name)) { err = "two cards are named " + gpu.name; return -1; }
            gpu.index = (int)x.i64("index", 0);
            if (gpu.index < 0) { err = "gpus." + gpu.name + ".index must be the card's nvidia-smi index (0 or more)"; return -1; }
            gpu.uuid = x.str("uuid");
            gpu.memory_gb = x.num("memory_gb", 0);
            gpu.batch = (int)x.i64("batch", 0);
            gpu.fraction = x.num("fraction", 0);
            m.gpus.push_back(gpu);
        }
    }
    if (const Json *r = j.get("roles")) {
        if (r->type != Json::Object) { err = "roles must be an object: role -> a card's name, or any"; return -1; }
        for (const auto &kv : r->o) {
            if (kv.second.type != Json::String) { err = "roles." + kv.first + " must be a card's name, or any"; return -1; }
            if (kv.second.s != "any" && !machine_gpu(m, kv.second.s)) { err = "roles." + kv.first + " names a card the file does not list: " + kv.second.s; return -1; }
            m.roles[kv.first] = kv.second.s;
        }
    }
    m.path_map.clear();
    if (const Json *p = j.get("path_map")) {
        if (p->type != Json::Object) { err = "path_map must be an object: a prefix written elsewhere -> the same tree here"; return -1; }
        for (const auto &kv : p->o) {
            if (!kv.first.empty() && kv.first[0] == '_') continue;
            if (kv.second.type != Json::String) { err = "path_map." + kv.first + " must be a path"; return -1; }
            m.path_map.push_back({kv.first, kv.second.s});
        }
    }
    return 0;
}

int machine_load(const std::string &root, MachineFile &m, std::string &err)
{
    m = MachineFile();
    for (const char *name : kMachineFiles) {
        std::string path = root + ORCH_SEP "configs" ORCH_SEP + name, text;
        if (!read_text(path, text)) continue;
        if (machine_parse(text, m, err)) { err = path + ": " + err; m = MachineFile(); return -1; }
        m.path = path;
        return 0;
    }
    return 0;
}

std::string machine_role_gpu(const MachineFile &m, const std::string &role, const std::string &fallback)
{
    auto it = m.roles.find(role);
    return it == m.roles.end() ? fallback : it->second;
}

std::string machine_summary(const MachineFile &m)
{
    if (m.path.empty() && m.gpus.empty() && m.roles.empty()) return "no machine file (configs\\machine.json): jobs ask for any card";
    std::string s = "cards from " + (m.path.empty() ? std::string("(a literal)") : m.path) + ":";
    for (size_t i = 0; i < m.gpus.size(); i++) {
        const MachineGpu &g = m.gpus[i];
        std::string mem = g.memory_gb > 0 ? ", " + std::to_string((int)g.memory_gb) + " GB" : std::string();
        s += (i ? ", " : " ") + g.name + " (index " + std::to_string(g.index) + mem + ")";
    }
    if (m.gpus.empty()) s += " no cards";
    s += "; roles";
    if (m.roles.empty()) s += " none";
    for (const auto &kv : m.roles) s += " " + kv.first + "=" + kv.second;
    return s;
}

/* ---- the other machines: configs\machines.json ---- */

const RemoteMachine *machines_find(const MachinesFile &f, const std::string &name)
{
    for (const RemoteMachine &x : f.machines) if (x.name == name) return &x;
    return nullptr;
}

int machines_parse(const std::string &text, MachinesFile &f, std::string &err)
{
    Json j;
    if (const char *e = json_parse(text, j)) { err = e; return -1; }
    if (j.type != Json::Object) { err = "the machines file is not a JSON object"; return -1; }
    f.machines.clear();
    const Json *ms = j.get("machines");
    if (!ms) return 0;
    if (ms->type != Json::Object) { err = "machines must be an object: a machine's name -> its fields"; return -1; }
    for (const auto &kv : ms->o) {
        if (!kv.first.empty() && kv.first[0] == '_') continue;            /* a comment */
        const Json &x = kv.second;
        RemoteMachine rm;
        rm.name = kv.first;
        if (rm.name.empty()) { err = "a machine needs a name"; return -1; }
        if (x.type != Json::Object) { err = "machines." + rm.name + " must be an object"; return -1; }
        rm.ssh = x.str("ssh");
        rm.slot = x.str("slot");
        rm.arch = x.str("arch");
        rm.ssh_client = x.str("ssh_client", "ssh");
        if (const Json *bin = x.get("bin_dir")) {
            if (bin->type != Json::String || bin->s.empty() || bin->s.find(':') != std::string::npos ||
                bin->s.find('\0') != std::string::npos) {
                err = "machines." + rm.name + ".bin_dir must be one nonempty POSIX directory for PATH";
                return -1;
            }
            rm.bin_dir = bin->s;
        }
        if (const Json *capacity = x.get("slot_capacity")) {
            if (capacity->type != Json::Number || !(capacity->n >= 1 && capacity->n <= 1024) ||
                capacity->n != static_cast<int>(capacity->n)) {
                err = "machines." + rm.name + ".slot_capacity must be a whole number in [1, 1024]";
                return -1;
            }
            rm.slot_capacity = static_cast<int>(capacity->n);
        }
        rm.gpu_numa_node = (int)x.i64("gpu_numa_node", -1);
        if (rm.name == "." || rm.name == ".." || rm.name.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-") != std::string::npos)
            { err = "invalid SSH worker name: " + rm.name; return -1; }
        if (!rm.ssh.empty() && rm.ssh.front() == '-') { err = "invalid SSH alias for " + rm.name; return -1; }
        if (rm.ssh.empty()) { err = "machines." + rm.name + ".ssh must name its ~/.ssh/config Host alias (it is driven over SSH only)"; return -1; }
        if (rm.slot.empty()) { err = "machines." + rm.name + ".slot must name the slot that keeps its cards (every job on it holds the slot)"; return -1; }
        if (const Json *g = x.get("gpus")) {
            if (g->type != Json::Array) { err = "machines." + rm.name + ".gpus must be an array of cards"; return -1; }
            if (!g->a.empty()) rm.gpu_index = (int)g->a.front().i64("index", 0);
            if (rm.gpu_index < 0) { err = "invalid GPU index for " + rm.name; return -1; }
            for (const Json &c : g->a) if (c.type == Json::Object && !c.str("name").empty()) rm.gpus.push_back(c.str("name"));
        }
        f.machines.push_back(rm);
    }
    return 0;
}

int machines_load(const std::string &root, MachinesFile &f, std::string &err)
{
    f = MachinesFile();
    std::string dir = root + ORCH_SEP "configs" ORCH_SEP, path = dir + "machines.local.json", text;
    if (!read_text(path, text)) {
        path = dir + "machines.json";
        if (!read_text(path, text)) return 0;
    }
    if (machines_parse(text, f, err)) { err = path + ": " + err; f = MachinesFile(); return -1; }
    f.path = path;
    return 0;
}

std::string machines_summary(const MachinesFile &f)
{
    if (f.machines.empty()) return f.path.empty() ? "no other machines (configs\\machines.json)" : "no other machines in " + f.path;
    std::string s = "other machines from " + f.path + ":";
    for (size_t i = 0; i < f.machines.size(); i++) {
        const RemoteMachine &x = f.machines[i];
        std::string cards;
        for (const std::string &g : x.gpus) cards += (cards.empty() ? "" : "+") + g;
        s += (i ? ", " : " ") + x.name + " (ssh " + x.ssh + (x.arch.empty() ? "" : ", " + x.arch) + (cards.empty() ? "" : ", " + cards) +
             "; slot " + x.slot + ")";
    }
    return s;
}

int machine_selftest()
{
    int fails = 0;
    auto check = [&](bool ok, const char *what) {
        if (!ok) { std::fprintf(stderr, "  orch_machine: FAIL %s\n", what); fails++; }
    };
    MachineFile m;
    std::string err;
    const char *good = "{\"gpus\": [{\"name\": \"pro6000\", \"index\": 1, \"uuid\": \"GPU-a\", \"memory_gb\": 96, \"batch\": 32, \"fraction\": 0.25},"
                       " {\"name\": \"pro4000\", \"index\": 0, \"uuid\": \"GPU-b\", \"memory_gb\": 24}],"
                       " \"roles\": {\"annotation\": \"pro6000\", \"explain\": \"pro4000\", \"spare\": \"any\"}}";
    int rc = machine_parse(good, m, err);
    check(rc == 0, ("parse a good file: " + err).c_str());
    check(m.gpus.size() == 2 && m.gpus[0].name == "pro6000" && m.gpus[0].index == 1 && m.gpus[0].uuid == "GPU-a" && m.gpus[0].batch == 32 &&
          m.gpus[1].index == 0 && m.gpus[1].batch == 0 && m.gpus[1].memory_gb == 24, "the cards' fields");
    check(machine_role_gpu(m, "annotation") == "pro6000" && machine_role_gpu(m, "explain") == "pro4000" && machine_role_gpu(m, "spare") == "any" &&
          machine_role_gpu(m, "nosuch") == "any" && machine_role_gpu(m, "nosuch", "none") == "none", "roles, and the fallback");
    check(machine_gpu(m, "pro4000") && machine_gpu(m, "pro4000")->uuid == "GPU-b" && machine_gpu(m, "x") == nullptr, "a card by name");
    check(machine_summary(m).find("roles annotation=pro6000 explain=pro4000") != std::string::npos &&
          machine_summary(m).find("pro6000 (index 1, 96 GB)") != std::string::npos, "the summary names the cards and the roles");
    /* no machine: every role answers the fallback */
    MachineFile none;
    check(machine_role_gpu(none, "annotation") == "any" && machine_summary(none).find("no machine file") != std::string::npos, "no machine file");
    /* refused: a role naming a card the file does not list; two cards of one name; not JSON; gpus not an array */
    MachineFile bad;
    check(machine_parse("{\"gpus\": [{\"name\": \"a\"}], \"roles\": {\"explain\": \"b\"}}", bad, err) == -1 && err.find("explain") != std::string::npos,
          "a role naming an unlisted card is refused");
    check(machine_parse("{\"gpus\": [{\"name\": \"a\"}, {\"name\": \"a\"}]}", bad, err) == -1, "two cards of one name are refused");
    check(machine_parse("{\"gpus\": 3}", bad, err) == -1, "gpus not an array is refused");
    check(machine_parse("nonsense", bad, err) == -1, "not JSON is refused");
    /* path_map: data written on another machine (comments skipped; not an object is refused) */
    MachineFile mapped;
    check(machine_parse("{\"path_map\": {\"_doc\": \"x\", \"D:/vesuvius\": \"/data/vesuvius\"}}", mapped, err) == 0 && mapped.path_map.size() == 1 &&
          mapped.path_map[0].first == "D:/vesuvius" && mapped.path_map[0].second == "/data/vesuvius", "path_map read");
    check(machine_parse("{\"path_map\": [1]}", bad, err) == -1, "path_map not an object is refused");
    /* the files: machine.local.json wins over machine.json; a missing pair is an empty machine; a broken file is an error */
    const char *tmp = temp_dir();
    std::string root = std::string(tmp ? tmp : ".") + ORCH_SEP "orch_machine_selftest_" + std::to_string(this_pid());
    make_dir(root);
    make_dir(root + ORCH_SEP "configs");
    MachineFile empty;
    check(machine_load(root, empty, err) == 0 && empty.path.empty() && empty.gpus.empty(), "no file: an empty machine");
    { std::ofstream f(root + ORCH_SEP "configs" ORCH_SEP "machine.json", std::ios::binary); f << good; }
    MachineFile from_main;
    rc = machine_load(root, from_main, err);
    check(rc == 0 && from_main.path == root + ORCH_SEP "configs" ORCH_SEP "machine.json" && from_main.gpus.size() == 2, ("machine.json read: " + err).c_str());
    { std::ofstream f(root + ORCH_SEP "configs" ORCH_SEP "machine.local.json", std::ios::binary); f << "{\"gpus\": [{\"name\": \"solo\", \"index\": 0}], \"roles\": {\"annotation\": \"solo\", \"explain\": \"solo\"}}"; }
    MachineFile local;
    rc = machine_load(root, local, err);
    check(rc == 0 && local.path == root + ORCH_SEP "configs" ORCH_SEP "machine.local.json" && local.gpus.size() == 1 && machine_role_gpu(local, "explain") == "solo",
          ("machine.local.json wins: " + err).c_str());
    { std::ofstream f(root + ORCH_SEP "configs" ORCH_SEP "machine.local.json", std::ios::binary); f << "{\"gpus\": ["; }
    MachineFile broken;
    rc = machine_load(root, broken, err);
    check(rc == -1 && err.find("machine.local.json") != std::string::npos && broken.gpus.empty(), "a broken file is an error naming the file");
    /* the other machines (configs\machines.json): name, ssh, slot, arch and cards; comments skipped; refused without an
     * ssh alias or a slot; no file = none; a broken file is an error naming the file */
    const char *machines = "{\"_doc\": \"x\", \"machines\": {\"_note\": \"a comment\","
                           " \"worker\": {\"ssh\": \"worker\", \"slot\": \"worker_gpu\", \"arch\": \"aarch64\", \"bin_dir\": \"installed tools/bin\", \"gpus\": [{\"name\": \"gpu0\", \"index\": 0}], \"lease_s\": 1800},"
                           " \"box2\": {\"ssh\": \"box2\", \"slot\": \"box2_gpu\"}}}";
    MachinesFile mf;
    rc = machines_parse(machines, mf, err);
    check(rc == 0 && mf.machines.size() == 2, ("parse a good machines file: " + err).c_str());
    const RemoteMachine *worker = machines_find(mf, "worker");
    check(worker && worker->ssh == "worker" && worker->slot == "worker_gpu" && worker->arch == "aarch64" && worker->gpus == std::vector<std::string>{"gpu0"} &&
          worker->bin_dir == "installed tools/bin" && machines_find(mf, "box2") && machines_find(mf, "box2")->bin_dir.empty() &&
          machines_find(mf, "box2")->gpus.empty() && !machines_find(mf, "_note") && !machines_find(mf, "nosuch"),
          "a machine's fields, comments skipped");
    check(machines_summary(mf).find("worker (ssh worker, aarch64, gpu0; slot worker_gpu)") != std::string::npos, "the machines summary");
    MachinesFile badm;
    check(machines_parse(R"({"machines":{"box":{"ssh":"box","slot":"jobs","bin_dir":["one","two"]}}})", badm, err) == -1 &&
          err.find("box.bin_dir") != std::string::npos, "bin_dir is a single host directory");
    check(machines_parse("{\"machines\": {\"x\": {\"slot\": \"s\"}}}", badm, err) == -1 && err.find("x.ssh") != std::string::npos, "a machine without ssh is refused");
    check(machines_parse("{\"machines\": {\"x\": {\"ssh\": \"x\"}}}", badm, err) == -1 && err.find("x.slot") != std::string::npos, "a machine without a slot is refused");
    check(machines_parse("{\"machines\": [1]}", badm, err) == -1, "machines not an object is refused");
    check(machines_parse("{\"machines\": {\"x\": {\"ssh\": \"x\", \"slot\": \"s\", \"gpus\": 3}}}", badm, err) == -1, "gpus not an array is refused");
    check(machines_parse("{}", badm, err) == 0 && badm.machines.empty(), "no machines key: none");
    MachinesFile nofile;
    check(machines_load(root, nofile, err) == 0 && nofile.path.empty() && nofile.machines.empty() &&
          machines_summary(nofile).find("no other machines") != std::string::npos, "no machines file: none");
    { std::ofstream f(root + ORCH_SEP "configs" ORCH_SEP "machines.json", std::ios::binary); f << machines; }
    MachinesFile fromfile;
    rc = machines_load(root, fromfile, err);
    check(rc == 0 && fromfile.path == root + ORCH_SEP "configs" ORCH_SEP "machines.json" && fromfile.machines.size() == 2, ("machines.json read: " + err).c_str());
    { std::ofstream f(root + ORCH_SEP "configs" ORCH_SEP "machines.json", std::ios::binary); f << "{\"machines\": {"; }
    MachinesFile brokenm;
    rc = machines_load(root, brokenm, err);
    check(rc == -1 && err.find("machines.json") != std::string::npos && brokenm.machines.empty(), "a broken machines file is an error naming the file");
    std::remove((root + ORCH_SEP "configs" ORCH_SEP "machines.json").c_str());
    std::remove((root + ORCH_SEP "configs" ORCH_SEP "machine.local.json").c_str());
    std::remove((root + ORCH_SEP "configs" ORCH_SEP "machine.json").c_str());
    remove_dir(root + ORCH_SEP "configs");
    remove_dir(root);
    std::fprintf(stderr, "  orch_machine selftest: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

}  /* namespace orch */
