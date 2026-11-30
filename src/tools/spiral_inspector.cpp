/* spiral_inspector.exe -- the spiral umbilicus inspector (src/inspector/si_app.h).
 *
 *   spiral_inspector.exe [--dataset <configs/inspector/<id>.json>] [--goto z,y,x]
 *   spiral_inspector.exe --shot <dataset.json> <z,y,x> <out.png>    the view at that spot (mesh point nearest y,x
 *                                                                    pinned, TM3R band and panel), off-screen: for agents
 *   spiral_inspector.exe --selftest                                  the module selftests (exit code = failures)
 *
 * Off-screen scripted tests: SPIRAL_TEST_OFFSCREEN=1 SPIRAL_TEST_SCRIPT=<file> [SPIRAL_TEST_SIZE=WxH]
 * [SPIRAL_TEST_BUSTED_LOG=<scratch .md>] (commands in si_app.cpp run_script). The log is
 * %LOCALAPPDATA%\VesuviusSpiralInspector\spiral_inspector.log. */

#include "../annotator/ann_io.h"
#include "../inspector/si_app.h"
#include "../inspector/si_data.h"

#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>

#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

static void attach_console()
{
    HANDLE err = GetStdHandle(STD_ERROR_HANDLE);
    if ((err == nullptr || err == INVALID_HANDLE_VALUE) && AttachConsole(ATTACH_PARENT_PROCESS)) {
        FILE *f = nullptr;
        freopen_s(&f, "CONOUT$", "w", stderr);
        freopen_s(&f, "CONOUT$", "w", stdout);
    }
}

static bool parse_zyx(const std::string &s, double &z, double &y, double &x)
{
    return std::sscanf(s.c_str(), "%lf , %lf , %lf", &z, &y, &x) == 3;
}

/* a dataset path as typed: absolute, else relative to the working directory, else to the repo root (an agent's
 * `--shot configs\inspector\X.json` works from anywhere) */
static std::string dataset_path(const std::string &p, const std::string &root)
{
    if (p.empty() || (p.size() > 1 && p[1] == ':') || p[0] == '\\' || p[0] == '/') return p;
    wchar_t full[MAX_PATH];
    if (GetFullPathNameW(ann::widen(p).c_str(), MAX_PATH, full, nullptr) && ann::file_exists(ann::narrow(full))) return ann::narrow(full);
    return root.empty() ? p : root + "\\" + p;
}

int WINAPI wWinMain(HINSTANCE inst, HINSTANCE, PWSTR, int show)
{
    int argc = 0;
    wchar_t **argvw = CommandLineToArgvW(GetCommandLineW(), &argc);
    std::vector<std::string> a;
    for (int i = 0; i < argc; i++) a.push_back(ann::narrow(argvw[i]));
    LocalFree(argvw);
    si::Options opt;
    wchar_t exe[MAX_PATH];
    GetModuleFileNameW(nullptr, exe, MAX_PATH);
    const std::string root = si::find_repo_root(ann::narrow(exe));
    for (size_t i = 1; i < a.size(); i++) {
        if (a[i] == "--selftest") {
            attach_console();
            const std::string base = (root.empty() ? std::string(".") : root) + "\\selftest";
            const std::string scratch = base + "\\spiral_inspector_" + std::to_string(GetCurrentProcessId());
            ann::make_dirs(scratch);
            const int fails = si::inspector_selftest(scratch, root.empty() ? std::string(".") : root);
            if (fails == 0) {                         /* scratch is removed after a pass, kept on failure */
                std::error_code ec;
                std::filesystem::path sp(scratch), bp(base);
                if (sp.parent_path() == bp) std::filesystem::remove_all(sp, ec);
            }
            std::printf("[spiral_inspector] selftest %s\n", fails ? "FAIL" : "PASS");
            std::fflush(stdout);
            std::fflush(stderr);
            return fails ? 1 : 0;
        }
        if (a[i] == "--dataset" && i + 1 < a.size()) opt.dataset = dataset_path(a[++i], root);
        else if (a[i] == "--goto" && i + 1 < a.size()) opt.has_goto = parse_zyx(a[++i], opt.goto_z, opt.goto_y, opt.goto_x);
        else if (a[i] == "--shot" && i + 3 < a.size()) {
            double z = 0, y = 0, x = 0;
            if (!parse_zyx(a[i + 2], z, y, x)) { attach_console(); std::fprintf(stderr, "--shot: z,y,x expected, got %s\n", a[i + 2].c_str()); return 2; }
            opt.dataset = dataset_path(a[i + 1], root);
            char buf[2048];
            std::snprintf(buf, sizeof buf, "slice %.0f\ncenter %.2f %.2f\nzoom 4\nwait\nhover %.2f %.2f\nwait\nshot %s\nquit\n", z, y, x, y, x,
                          a[i + 3].c_str());
            opt.shot = buf;
            i += 3;
        } else {
            attach_console();
            std::fprintf(stderr, "usage: spiral_inspector.exe [--dataset <json>] [--goto z,y,x] | --shot <dataset> <z,y,x> <png> | --selftest\n");
            return 2;
        }
    }
    return si::inspector_main(inst, show, opt);
}
