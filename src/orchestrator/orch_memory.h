#ifndef ORCH_MEMORY_H
#define ORCH_MEMORY_H

#include "orch_json.h"
#include <string>
#include <vector>

namespace orch {

/* Autopilot's moving-window memory recommender (EuroSys 2020, section 3.2.2),
 * adapted to batch work: one whole-attempt peak per observation. Interrupted,
 * failed and still-running attempts are lower bounds, never evidence to shrink.
 * No process control lives here. All sizes are GiB; times are Unix seconds. */
struct MemoryConfig {
    double window_s = 14 * 86400, half_life_s = 48 * 3600, stabilization_s = 3600;
    double margin = 0.10, oom_growth = 1.20;
    int min_samples = 3;
};
struct MemoryPolicy {
    std::string mode = "manual", key, tolerance = "minimal";
    double min_gb = 0.25, max_gb = 0;  // zero means no user upper bound
};
struct MemorySample {
    double time = 0, peak_gb = 0;
    bool complete = false, oom = false;
    double cap_gb = 0;              // actual enforced cap, when known
};
const char *memory_config_read(const Json &j, MemoryConfig &c);
const char *memory_policy_read(const Json &resources, MemoryPolicy &p);
void memory_policy_write(Json &resources, const MemoryPolicy &p);
Json memory_predict(const std::vector<MemorySample> &samples, const MemoryPolicy &p,
                    const MemoryConfig &c, double fallback_gb, double now);
int memory_selftest();

}  // namespace orch
#endif
