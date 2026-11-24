#include "ann_platform.h"

#include "ann_io.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#include <shellapi.h>
#include <commdlg.h>
#ifdef _MSC_VER
#pragma comment(lib, "comdlg32.lib")
#endif
#include <tlhelp32.h>
#else
#include <dirent.h>
#include <execinfo.h>
#include <signal.h>
#include <spawn.h>
#include <sys/resource.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <thread>

#ifndef _WIN32
extern char **environ;
#endif

namespace ann {

std::string choose_zip(const std::string &initial, bool save)
{
#ifdef _WIN32
    wchar_t path[32768]={0};
    std::wstring start=widen(initial);
    OPENFILENAMEW of={sizeof(of)};
    of.lpstrFile=path;of.nMaxFile=32768;of.lpstrFilter=L"Annotation ZIP\0*.zip\0\0";
    of.lpstrInitialDir=start.c_str();of.lpstrDefExt=L"zip";
    of.Flags=OFN_NOCHANGEDIR|OFN_PATHMUSTEXIST|(save?OFN_OVERWRITEPROMPT:OFN_FILEMUSTEXIST);
    return (save?GetSaveFileNameW(&of):GetOpenFileNameW(&of))?narrow(path):std::string();
#else
    (void)initial;(void)save;return {}; // editable path field is available on every platform
#endif
}

bool open_annotator_config(const std::string &config, std::string &error)
{
#ifdef _WIN32
    wchar_t exe[32768]={0};GetModuleFileNameW(nullptr,exe,32768);
    if(config.find('"')!=std::string::npos){error="Invalid config path";return false;}
    std::wstring args=L"--config \""+widen(config)+L"\"";
    auto result=ShellExecuteW(nullptr,L"open",exe,args.c_str(),nullptr,SW_SHOWNORMAL);
    if((INT_PTR)result<=32){error="Could not open the imported workspace";return false;}
    return true;
#else
    char exe[4096]={0};ssize_t n=readlink("/proc/self/exe",exe,sizeof(exe)-1);
    if(n<=0){error="Cannot locate annotator executable";return false;}
    char *args[]={exe,const_cast<char*>("--config"),const_cast<char*>(config.c_str()),nullptr};
    pid_t pid=0;int rc=posix_spawn(&pid,exe,nullptr,nullptr,args,environ);
    if(rc){error=std::strerror(rc);return false;}return true;
#endif
}

std::string app_data_dir(const std::string &app)
{
#ifdef _WIN32
    const char *la = std::getenv("LOCALAPPDATA");
    return join_path(la ? la : "C:\\", app);
#else
    const char *la = std::getenv("LOCALAPPDATA");
    if (la && *la) return join_path(la, app);
    const char *xs = std::getenv("XDG_STATE_HOME");
    if (xs && *xs) return join_path(xs, app);
    const char *home = std::getenv("HOME");
    return join_path(join_path(home && *home ? home : "/tmp", ".local/state"), app);
#endif
}

std::string venv_python(const std::string &root)
{
#ifdef _WIN32
    return join_path(root, "python\\.venv\\Scripts\\python.exe");
#else
    return join_path(root, "python/.venv/bin/python");
#endif
}

void open_url(const std::string &url)
{
#ifdef _WIN32
    std::wstring w = widen(url);
    std::thread([w] { ShellExecuteW(nullptr, L"open", w.c_str(), nullptr, nullptr, SW_SHOWNORMAL); }).detach();
#else
    std::thread([url] {
        pid_t pid = 0;
        const char *argv[] = {"xdg-open", url.c_str(), nullptr};
        if (posix_spawnp(&pid, "xdg-open", nullptr, nullptr, const_cast<char *const *>(argv), environ) == 0) {
            int status = 0;
            waitpid(pid, &status, 0);
        }
    }).detach();
#endif
}

uint64_t page_faults()
{
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    pmc.cb = sizeof pmc;
    return GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc) ? pmc.PageFaultCount : 0;
#else
    struct rusage u;
    return getrusage(RUSAGE_SELF, &u) == 0 ? (uint64_t)u.ru_minflt + (uint64_t)u.ru_majflt : 0;
#endif
}

std::string ui_font_path()
{
#ifdef _WIN32
    const char *const candidates[] = {"C:\\Windows\\Fonts\\segoeui.ttf"};
#else
    const char *const candidates[] = {"/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/TTF/DejaVuSans.ttf",
                                      "/usr/share/fonts/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
                                      "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"};
#endif
    for (const char *p : candidates)
        if (file_exists(p)) return p;
    return "";
}

int count_other_processes(const std::string &name)
{
#ifdef _WIN32
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap == INVALID_HANDLE_VALUE) return 0;
    PROCESSENTRY32W pe;
    pe.dwSize = sizeof pe;
    int n = 0;
    DWORD self = GetCurrentProcessId();
    std::wstring exe = widen(name + ".exe");
    for (BOOL ok = Process32FirstW(snap, &pe); ok; ok = Process32NextW(snap, &pe))
        if (pe.th32ProcessID != self && _wcsicmp(pe.szExeFile, exe.c_str()) == 0) n++;
    CloseHandle(snap);
    return n;
#else
    int n = 0;
    DIR *d = opendir("/proc");
    if (!d) return 0;
    std::string self = std::to_string(getpid());
    while (struct dirent *e = readdir(d)) {
        if (!std::isdigit((unsigned char)e->d_name[0]) || self == e->d_name) continue;
        std::string comm;
        if (!read_file(std::string("/proc/") + e->d_name + "/comm", comm)) continue;
        while (!comm.empty() && (comm.back() == '\n' || comm.back() == ' ')) comm.pop_back();
        if (comm == name.substr(0, 15)) n++;              /* comm holds at most 15 characters */
    }
    closedir(d);
    return n;
#endif
}

#ifndef _WIN32
static void (*g_crash_log)(const std::string &) = nullptr;

static void crash_signal(int sig)
{
    if (g_crash_log) {
        g_crash_log("CRASH: signal " + std::to_string(sig));
        void *frames[64];
        int n = backtrace(frames, 64);
        char **names = backtrace_symbols(frames, n);
        for (int i = 0; names && i < n; i++) g_crash_log(std::string("  ") + names[i]);
    }
    signal(sig, SIG_DFL);
    raise(sig);
}
#endif

void install_crash_log(void (*log)(const std::string &line))
{
#ifdef _WIN32
    (void)log;
#else
    g_crash_log = log;
    for (int sig : {SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGABRT}) signal(sig, crash_signal);
#endif
}

/* ---- paths written on another machine ----------------------------------------------- */

static std::mutex g_map_mu;
static std::vector<std::pair<std::string, std::string>> g_map;    /* forward slashes, no trailing slash, longest first */
static std::string g_root;                                        /* local_path's root when it is given none */

void set_path_root(const std::string &root)
{
    std::lock_guard<std::mutex> lk(g_map_mu);
    g_root = root;
}

static std::string slashes(std::string s)
{
    std::replace(s.begin(), s.end(), '\\', '/');
    return s;
}

static std::string lower(std::string s)
{
    for (char &c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

static bool is_drive(const std::string &s) { return s.size() >= 2 && std::isalpha((unsigned char)s[0]) && s[1] == ':'; }
static bool is_unc(const std::string &s) { return s.size() >= 2 && (s[0] == '\\' || s[0] == '/') && (s[1] == '\\' || s[1] == '/'); }
static bool is_absolute(const std::string &s) { return is_drive(s) || (!s.empty() && (s[0] == '/' || s[0] == '\\')); }

void set_path_map(const std::vector<std::pair<std::string, std::string>> &map)
{
    std::vector<std::pair<std::string, std::string>> m;
    for (const auto &kv : map) {
        std::string k = slashes(kv.first), v = slashes(kv.second);
        while (k.size() > 1 && k.back() == '/') k.pop_back();
        while (v.size() > 1 && v.back() == '/') v.pop_back();
        if (!k.empty()) m.push_back({k, v});
    }
    std::stable_sort(m.begin(), m.end(), [](const std::pair<std::string, std::string> &a, const std::pair<std::string, std::string> &b) {
        return a.first.size() > b.first.size();
    });
    std::lock_guard<std::mutex> lk(g_map_mu);
    g_map = m;
}

/* the components after the anchor: "D:/a/b" -> a b; "/a/b" -> a b; "//server/share/a" -> a */
static std::vector<std::string> components(const std::string &s)
{
    std::string f = slashes(s);
    size_t at = 0;
    if (is_drive(f)) at = 2;
    else if (is_unc(f)) {
        size_t a = f.find('/', 2), b = a == std::string::npos ? a : f.find('/', a + 1);
        at = b == std::string::npos ? f.size() : b;
    }
    std::vector<std::string> out;
    while (at < f.size()) {
        while (at < f.size() && f[at] == '/') at++;
        size_t e = f.find('/', at);
        if (e == std::string::npos) e = f.size();
        if (e > at) out.push_back(f.substr(at, e - at));
        at = e;
    }
    return out;
}

static std::set<std::string> top_entries(const std::string &root)
{
    std::set<std::string> out;
    for (bool dirs : {true, false})
        for (const std::string &n : list_entries(root, "*", dirs)) out.insert(lower(n));
    return out;
}

std::string local_path(const std::string &p, const std::string &root_in, const std::string &base)
{
    std::string root = root_in;
    if (root.empty()) {
        std::lock_guard<std::mutex> lk(g_map_mu);
        root = g_root;
    }
    if (p.empty()) return base.empty() ? root : base;
    if (!is_absolute(p)) return join_path(base.empty() ? root : base, p);
#ifdef _WIN32
    bool foreign = !is_drive(p) && !is_unc(p);            /* a POSIX path, read on Windows */
#else
    bool foreign = is_drive(p) || is_unc(p) || p[0] == '\\';
#endif
    if (!foreign && (file_exists(p) || dir_exists(p))) return p;
    std::string fs = slashes(p);
    {
        std::lock_guard<std::mutex> lk(g_map_mu);
        for (const auto &kv : g_map) {
            const std::string &pre = kv.first;
            bool win = is_drive(pre) || is_unc(pre);
            bool hit = win ? (lower(fs).compare(0, pre.size() + 1, lower(pre) + "/") == 0 || lower(fs) == lower(pre))
                           : (fs.compare(0, pre.size() + 1, pre + "/") == 0 || fs == pre);
            if (hit) return join_path(kv.second, fs.size() > pre.size() + 1 ? fs.substr(pre.size() + 1) : std::string());
        }
    }
    std::vector<std::string> parts = components(p);
    std::set<std::string> tops = top_entries(root);
    for (size_t i = parts.size(); i-- > 0;) {
        if (!tops.count(lower(parts[i]))) continue;
        std::string cand = root;
        for (size_t k = i; k < parts.size(); k++) cand = join_path(cand, parts[k]);
        if (file_exists(cand) || dir_exists(cand)) return cand;
    }
    return p;
}

/* ---- selftest -------------------------------------------------------------------- */

int platform_selftest(const std::string &dir)
{
    int fails = 0;
    auto check = [&](bool ok, const char *what) { if (!ok) { std::fprintf(stderr, "  ann_platform: FAIL %s\n", what); fails++; } };
    /* paths compare by their text with one kind of slash (and any case on Windows) */
    auto same = [](const std::string &a, const std::string &b) {
#ifdef _WIN32
        return lower(slashes(a)) == lower(slashes(b));
#else
        return slashes(a) == slashes(b);
#endif
    };
    std::string root = join_path(dir, "platform_clone");
    std::string boxes = join_path(join_path(join_path(root, "output"), "ink_x"), "boxes"), want = join_path(boxes, "b.json");
    make_dirs(boxes);
    make_dirs(join_path(root, "configs"));
    write_atomic(want, "{}");
    check(same(local_path("output/ink_x/boxes/b.json", root), want), "relative: under the root");
    check(same(local_path("b.json", root, boxes), want), "relative: under the base");
    check(local_path(want, root) == want, "absolute and here: unchanged");
#ifdef _WIN32
    check(same(local_path("/home/u/vesuvius-c/output/ink_x/boxes/b.json", root), want), "another machine's checkout (POSIX): the tail here");
#else
    check(same(local_path("D:\\work\\vesuvius-c\\output\\ink_x\\boxes\\b.json", root), want), "another machine's checkout (Windows): the tail here");
    check(same(local_path("/home/someone/vesuvius-c/output/ink_x/boxes/b.json", root), want), "another machine's checkout (POSIX): the tail here");
#endif
    check(local_path("D:/nowhere/at/all.json", root) == "D:/nowhere/at/all.json", "nothing matches: as written");
    set_path_map({{"E:\\Data\\Vesuvius", join_path(root, "output")}});
    check(same(local_path("e:/data/vesuvius/ink_x/boxes/b.json", root), want), "a path_map prefix (written on Windows: any case)");
    set_path_map({});
    check(app_data_dir("VesuviusTest").find("VesuviusTest") != std::string::npos, "the app data folder");
    check(venv_python("R").find("python") != std::string::npos, "the venv interpreter");
    check(page_faults() > 0, "page faults counted");
    check(count_other_processes("no_such_tool_ever") == 0, "no other copies of a missing tool");
    std::fprintf(stderr, "  ann_platform selftest: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

}  // namespace ann
