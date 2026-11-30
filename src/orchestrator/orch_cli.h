#ifndef ORCH_CLI_H
#define ORCH_CLI_H

/* orch_cli -- the orchestrator's command line: the server, the client
 * commands agents use, the job shim and the selftest's child process. */

#include <string>
#include <vector>

namespace orch {

/* args: UTF-8, without the program name. Returns the process exit code. */
int cli_main(const std::vector<std::string> &args, const std::wstring &raw_shim_command);

}  // namespace orch

#endif
