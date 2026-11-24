/* annotator.exe -- the native ink annotator (src/annotator/ann_app.h). `annotator.exe --selftest` runs the module
 * selftests and exits with the number of failures. `annotator.exe --distortion <region dir> <out dir>` writes a line's
 * distortion levels and suggestion (src/annotator/ann_distort.h) for tests and evidence. The workspace is the one
 * configs\ink\readerv2_annotate.json names. */

#include "../annotator/ann_app.h"
#include "../annotator/ann_distort.h"
#include "../annotator/ann_io.h"
#include "../annotator/ann_contrast.h"
#include "../annotator/ann_platform.h"
#include "../annotator/ann_workspace.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#else
#include <unistd.h>
#endif

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

/* Headless hand-off: use the same ZIP backend as Tools, without initializing a window or a GPU.
 * Arguments are passed directly to Python, never through a shell. */
static int pack_result(const std::vector<std::string> &args)
{
    const std::string root = ann::find_repo_root(), py = ann::venv_python(root);
    std::vector<std::string> command = {py, "-u", ann::join_path(root, "scripts/ink/annotator_pack.py")};
    command.insert(command.end(), args.begin(), args.end());
#ifdef _WIN32
    /* CRT argv quoting, including embedded quotes and trailing backslashes. */
    std::wstring cmd;
    for (const std::string &s : command) {
        if (!cmd.empty()) cmd += L' ';
        cmd += L'"';
        size_t slashes = 0;
        for (wchar_t c : ann::widen(s)) {
            if (c == L'\\') { slashes++; continue; }
            cmd.append(slashes * (c == L'"' ? 2 : 1) + (c == L'"' ? 1 : 0), L'\\');
            slashes = 0;
            cmd += c;
        }
        cmd.append(slashes * 2, L'\\');
        cmd += L'"';
    }
    STARTUPINFOW si = {};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    si.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE);
    si.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    PROCESS_INFORMATION pi = {};
    if (!CreateProcessW(ann::widen(py).c_str(), &cmd[0], nullptr, nullptr, TRUE, CREATE_NO_WINDOW,
                        nullptr, nullptr, &si, &pi)) {
        std::fprintf(stderr, "Cannot start ZIP export: %s (Windows error %lu)\n", py.c_str(), GetLastError());
        return 1;
    }
    CloseHandle(pi.hThread);
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hProcess);
    return (int)code;
#else
    std::vector<char *> argv;
    for (std::string &s : command) argv.push_back(&s[0]);
    argv.push_back(nullptr);
    execv(py.c_str(), argv.data());
    std::perror("Cannot start ZIP export");
    return 1;
#endif
}

#ifdef _WIN32
int WINAPI wWinMain(HINSTANCE inst, HINSTANCE, PWSTR, int show)
{
    int argc = 0;
    wchar_t **argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    const std::wstring mode = argc >= 2 ? std::wstring(argv[1]) : std::wstring();
    std::string a2 = argc >= 3 ? ann::narrow(argv[2]) : std::string(), a3 = argc >= 4 ? ann::narrow(argv[3]) : std::string();
    std::string a4 = argc >= 5 ? ann::narrow(argv[4]) : std::string();
    std::vector<std::string> pack_args;
    if (mode == L"--pack-result") for (int i = 2; i < argc; i++) pack_args.push_back(ann::narrow(argv[i]));
    const int nargs = argc;
    LocalFree(argv);
    if (mode == L"--config" && !a2.empty()) _putenv_s("RV2A_CONFIG", a2.c_str());
    const bool selftest = mode == L"--selftest", distortion = mode == L"--distortion", clahe = mode == L"--clahe-test";
    const bool pack = mode == L"--pack-result";
    if (!selftest && !distortion && !clahe && !pack) return ann::annotator_main(inst, show);
    HANDLE err = GetStdHandle(STD_ERROR_HANDLE);
    if ((err == nullptr || err == INVALID_HANDLE_VALUE) && AttachConsole(ATTACH_PARENT_PROCESS)) {
        FILE *f = nullptr;
        freopen_s(&f, "CONOUT$", "w", stderr);
        if (distortion || pack) freopen_s(&f, "CONOUT$", "w", stdout);
    }
    if (pack) return pack_result(pack_args);
    if (clahe) {
        ann::Gray8 image, valid;
        std::atomic<bool> cancel{false};
        std::string error;
        bool ok = nargs == 5 && ann::png_read_gray8(a2, image, error) && ann::png_read_gray8(a3, valid, error) &&
                  ann::clahe_display(image, valid, cancel, nullptr, error) &&
                  ann::png_write_gray8(a4, image.px.data(), image.w, image.h, error);
        if (!ok) std::fprintf(stderr, "CLAHE test: %s\n", error.c_str());
        std::fflush(stderr);
        return ok ? 0 : 1;
    }
    if (distortion) {
        if (nargs != 4) {
            std::fprintf(stderr, "usage: annotator.exe --distortion <region dir> <out dir>\n");
            return 2;
        }
        const int rc = ann::distort_tool(a2, a3);
        std::fflush(stdout);
        std::fflush(stderr);
        return rc;
    }
    wchar_t tmp[MAX_PATH];
    GetTempPathW(MAX_PATH, tmp);
    std::string scratch = ann::narrow(tmp) + "annotator_selftest_" + std::to_string(GetCurrentProcessId());
    int fails = ann::annotator_selftest(scratch);
    std::fflush(stderr);
    return fails ? 1 : 0;
}
#else
/* POSIX (the toolchain port, 2026-10-13): the same modes; the window is GLFW + OpenGL 3.3 */
int main(int argc, char **argv)
{
    const std::string mode = argc >= 2 ? argv[1] : "";
    std::string a2 = argc >= 3 ? argv[2] : "", a3 = argc >= 4 ? argv[3] : "", a4 = argc >= 5 ? argv[4] : "";
    if (mode == "--config" && !a2.empty()) setenv("RV2A_CONFIG", a2.c_str(), 1);
    if (mode == "--pack-result") return pack_result(std::vector<std::string>(argv + 2, argv + argc));
    const bool selftest = mode == "--selftest", distortion = mode == "--distortion", clahe = mode == "--clahe-test";
    if (!selftest && !distortion && !clahe) return ann::annotator_main(nullptr, 0);
    if (clahe) {
        ann::Gray8 image, valid;
        std::atomic<bool> cancel{false};
        std::string error;
        bool ok = argc == 5 && ann::png_read_gray8(a2, image, error) && ann::png_read_gray8(a3, valid, error) &&
                  ann::clahe_display(image, valid, cancel, nullptr, error) &&
                  ann::png_write_gray8(a4, image.px.data(), image.w, image.h, error);
        if (!ok) std::fprintf(stderr, "CLAHE test: %s\n", error.c_str());
        return ok ? 0 : 1;
    }
    if (distortion) {
        if (argc != 4) {
            std::fprintf(stderr, "usage: annotator --distortion <region dir> <out dir>\n");
            return 2;
        }
        return ann::distort_tool(a2, a3);
    }
    const char *tmp = std::getenv("TMPDIR");
    std::string scratch = std::string(tmp && *tmp ? tmp : "/tmp") + "/annotator_selftest_" + std::to_string(getpid());
    int fails = ann::annotator_selftest(scratch);
    std::fflush(stderr);
    return fails ? 1 : 0;
}
#endif
