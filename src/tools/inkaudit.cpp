/* inkaudit.exe -- the ink audit (src/inkaudit/ia_app.h, docs/inkaudit.md): mark false positives / false negatives on a
 * fine-tune run's map and list the training strokes that caused them. `inkaudit.exe --selftest` runs the module
 * selftests and exits with 1 on any failure. The workspace is the one configs\ink\readerv2_annotate.json names. */

#include "../inkaudit/ia_app.h"
#include "../annotator/ann_io.h"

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

#include <cstdio>
#include <cstdlib>
#include <string>

#ifdef _WIN32
int WINAPI wWinMain(HINSTANCE inst, HINSTANCE, PWSTR, int show)
{
    int argc = 0;
    wchar_t **argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    bool selftest = argc >= 2 && std::wstring(argv[1]) == L"--selftest";
    LocalFree(argv);
    if (!selftest) return ia::inkaudit_main(inst, show);
    HANDLE err = GetStdHandle(STD_ERROR_HANDLE);
    if ((err == nullptr || err == INVALID_HANDLE_VALUE) && AttachConsole(ATTACH_PARENT_PROCESS)) {
        FILE *f = nullptr;
        freopen_s(&f, "CONOUT$", "w", stderr);
    }
    wchar_t tmp[MAX_PATH];
    GetTempPathW(MAX_PATH, tmp);
    std::string scratch = ann::narrow(tmp) + "inkaudit_selftest_" + std::to_string(GetCurrentProcessId());
    int fails = ia::inkaudit_selftest(scratch);
    std::fflush(stderr);
    return fails ? 1 : 0;
}
#else
/* POSIX (the toolchain port, 2026-10-13): the same modes; the window is GLFW + OpenGL 3.3 */
int main(int argc, char **argv)
{
    bool selftest = argc >= 2 && std::string(argv[1]) == "--selftest";
    if (!selftest) return ia::inkaudit_main(nullptr, 0);
    const char *tmp = std::getenv("TMPDIR");
    std::string scratch = std::string(tmp && *tmp ? tmp : "/tmp") + "/inkaudit_selftest_" + std::to_string(getpid());
    int fails = ia::inkaudit_selftest(scratch);
    std::fflush(stderr);
    return fails ? 1 : 0;
}
#endif
