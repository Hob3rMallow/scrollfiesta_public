#ifndef ORCH_DASHBOARD_H
#define ORCH_DASHBOARD_H

/* orch_dashboard -- the orchestrator's web page (GET / on 127.0.0.1:8790): the
 * machine (memory, CPU, GPUs, slots) and the jobs, refreshed every two seconds;
 * a job's record and log tail on click, with cancel / stop / hold / release.
 * Self-contained HTML + JS over the JSON API. */

#include <string>

namespace orch {

const std::string &dashboard_html();

}  // namespace orch

#endif
