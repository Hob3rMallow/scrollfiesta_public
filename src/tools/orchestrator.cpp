/* orchestrator -- entry point. The service, its client commands, the job shim
 * and the selftest live in src/orchestrator (orch_cli.cpp dispatches). */

#include "orchestrator/orch_cli.h"
#include "orchestrator/orch_proc.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <shellapi.h>
#endif

#include <string>
#include <vector>

#ifdef _WIN32
int wmain(int argc, wchar_t **argv)
{
    std::vector<std::string> args;
    for (int i = 1; i < argc; i++) args.push_back(orch::narrow(argv[i]));
    /* the shim's command line goes on exactly as the orchestrator quoted it */
    std::wstring raw = argc >= 4 ? std::wstring(argv[3]) : std::wstring();
    return orch::cli_main(args, raw);
}
#else
int main(int argc, char **argv)
{
    /* POSIX: arguments are UTF-8 already, and the shim takes its command as arguments */
    std::vector<std::string> args;
    for (int i = 1; i < argc; i++) args.push_back(argv[i]);
    return orch::cli_main(args, std::wstring());
}
#endif
