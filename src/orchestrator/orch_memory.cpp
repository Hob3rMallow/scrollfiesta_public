#include "orch_memory.h"
#include <algorithm>
#include <cmath>
#include <cstdio>

namespace orch {

static bool number(const Json &j, const char *key, double &value, double lo, double hi)
{
    const Json *x = j.get(key);
    if (!x) return true;
    if (x->type != Json::Number || !std::isfinite(x->n) || x->n < lo || x->n > hi) return false;
    value = x->n;
    return true;
}

const char *memory_config_read(const Json &j, MemoryConfig &c)
{
    if (j.type != Json::Object) return "memory_prediction must be an object";
    if (!number(j, "window_s", c.window_s, 60, 90 * 86400) ||
        !number(j, "half_life_s", c.half_life_s, 60, 90 * 86400) ||
        !number(j, "stabilization_s", c.stabilization_s, 0, 86400) ||
        !number(j, "margin", c.margin, 0, 1) || !number(j, "oom_growth", c.oom_growth, 1.01, 4))
        return "invalid memory_prediction window, half life, stabilization, margin or OOM growth";
    double n = c.min_samples;
    if (!number(j, "min_samples", n, 1, 100) || std::floor(n) != n) return "memory_prediction.min_samples must be an integer in [1, 100]";
    c.min_samples = (int)n;
    return nullptr;
}

const char *memory_policy_read(const Json &r, MemoryPolicy &p)
{
    for (const char *key : {"mem_mode", "mem_key", "mem_tolerance"})
        if (const Json *v = r.get(key)) if (v->type != Json::String) return "mem_mode, mem_key and mem_tolerance must be strings";
    p.mode = r.str("mem_mode", "manual");
    p.key = r.str("mem_key");
    p.tolerance = r.str("mem_tolerance", "minimal");
    if (p.mode != "manual" && p.mode != "auto") return "resources.mem_mode is manual or auto";
    if (p.key.size() > 256) return "resources.mem_key is at most 256 bytes";
    if (p.tolerance != "minimal" && p.tolerance != "low" && p.tolerance != "intermediate")
        return "resources.mem_tolerance is minimal, low or intermediate";
    if (!number(r, "mem_min_gb", p.min_gb, 0.001, 1048576) ||
        !number(r, "mem_max_gb", p.max_gb, 0, 1048576) || (p.max_gb > 0 && p.max_gb < p.min_gb))
        return "memory bounds must be finite, positive and ordered (mem_max_gb 0 means unbounded)";
    return nullptr;
}

void memory_policy_write(Json &r, const MemoryPolicy &p)
{
    r.set("mem_mode", Json::string(p.mode));
    if (!p.key.empty()) r.set("mem_key", Json::string(p.key));
    r.set("mem_tolerance", Json::string(p.tolerance));
    r.set("mem_min_gb", Json::number(p.min_gb));
    r.set("mem_max_gb", Json::number(p.max_gb));
}

static double raw_prediction(const std::vector<MemorySample> &samples, const MemoryPolicy &p,
                             const MemoryConfig &c, double at)
{
    std::vector<std::pair<double, double>> histogram;
    double peak = 0, total = 0;
    double newest = 0;
    for (const MemorySample &s : samples)
        if (s.complete && !s.oom && s.time <= at && s.time >= at - c.window_s) newest = std::max(newest, s.time);
    for (const MemorySample &s : samples) {
        if (!s.complete || s.oom || s.time > at || s.time < at - c.window_s) continue;
        peak = std::max(peak, s.peak_gb);
        // Load-adjusted histogram, eqs. (1), (3): memory magnitude * decayed count.
        // Rescale every weight by the same factor to avoid all-zero weights
        // after a long idle interval. Relative weights/percentiles are unchanged.
        double weight = s.peak_gb * std::exp2(-(newest - s.time) / c.half_life_s);
        histogram.push_back({s.peak_gb, weight});
        total += weight;
    }
    if (p.tolerance == "minimal" || histogram.empty()) return peak;
    std::sort(histogram.begin(), histogram.end());
    double target = total * (p.tolerance == "low" ? 0.98 : 0.60), sum = 0, quantile = peak;
    for (const auto &b : histogram) { sum += b.second; if (sum >= target) { quantile = b.first; break; } }
    return p.tolerance == "intermediate" ? std::max(quantile, 0.5 * peak) : quantile;
}

Json memory_predict(const std::vector<MemorySample> &input, const MemoryPolicy &p,
                    const MemoryConfig &c, double fallback_gb, double now)
{
    std::vector<MemorySample> samples;
    int complete = 0, ooms = 0, recent = 0;
    double lower_bound = 0, last = 0;
    for (const MemorySample &s : input) {
        if (!std::isfinite(s.time) || !std::isfinite(s.peak_gb) || !std::isfinite(s.cap_gb) ||
            s.time <= 0 || s.time > now || s.time < now - c.window_s - c.stabilization_s ||
            s.peak_gb < 0 || s.peak_gb > 1048576 || s.cap_gb < 0 || s.cap_gb > 2097152 ||
            (s.peak_gb == 0 && !(s.oom && s.cap_gb > 0))) continue;
        samples.push_back(s);
        if (s.time >= now - c.window_s) {
            recent++;
            if (s.complete && !s.oom) complete++;
            if (s.oom) ooms++;
            last = std::max(last, s.time);
        }
        // Censored runs must never teach us that a tiny startup peak was enough.
        if (!s.complete || s.oom) {
            double bound = s.oom ? std::max(s.peak_gb, s.cap_gb) * c.oom_growth : s.peak_gb;
            lower_bound = std::max(lower_bound, bound);
        }
    }
    double raw = raw_prediction(samples, p, c, now);
    // Exact maximum over the last stabilization interval. Between arrivals and
    // expirations all histogram weights scale equally, so the quantile is constant.
    if (c.stabilization_s > 0) {
        double start = now - c.stabilization_s;
        raw = std::max(raw, raw_prediction(samples, p, c, start));
        for (const MemorySample &s : samples) {
            if (s.time >= start) raw = std::max(raw, raw_prediction(samples, p, c, s.time));
            double expires = s.time + c.window_s;
            if (expires >= start && expires <= now) {
                raw = std::max(raw, raw_prediction(samples, p, c, expires));
                raw = std::max(raw, raw_prediction(samples, p, c, expires + 0.001));
            }
        }
    }
    bool ready = complete >= c.min_samples;
    double estimate = std::max(raw, lower_bound) * (1 + c.margin);
    if (!ready) estimate = std::max(estimate, fallback_gb);
    estimate = std::max(estimate, p.min_gb);
    double bounded = p.max_gb > 0 ? std::min(estimate, p.max_gb) : estimate;
    Json out = Json::object();
    out.set("algorithm", Json::string("autopilot-moving-window-batch-v1"));
    out.set("mode", Json::string(p.mode));
    out.set("tolerance", Json::string(p.tolerance));
    out.set("requested_gb", Json::number(fallback_gb));
    out.set("raw_gb", Json::number(raw));
    out.set("lower_bound_gb", Json::number(lower_bound));
    out.set("unbounded_gb", Json::number(estimate));
    out.set("recommended_gb", Json::number(bounded));
    out.set("samples", Json::number(recent));
    out.set("complete_samples", Json::number(complete));
    out.set("oom_samples", Json::number(ooms));
    out.set("last_sample_epoch", Json::number(last));
    out.set("ready", Json::boolean(ready));
    out.set("capped", Json::boolean(bounded < estimate));
    out.set("reason", Json::string(bounded < estimate ? "upper bound is below the estimate; raise mem_max_gb before automatic admission" :
        ready ? "historical attempt peaks with safety margin and delayed reductions" :
        "warming up: keep the requested claim until enough successful runs; observed peaks can raise it"));
    return out;
}

int memory_selftest()
{
    int fails = 0;
    auto check = [&](bool ok, const char *why) { if (!ok) { std::fprintf(stderr, "  memory: %s\n", why); fails++; } };
    MemoryConfig c; MemoryPolicy p;
    const double now = 2000000;
    std::vector<MemorySample> s;
    auto predict = [&] { return memory_predict(s, p, c, 64, now); };
    check(predict().num("recommended_gb") == 64 && !predict().flag("ready"), "cold start lost fallback");
    s = {{now - 300, 8, true}, {now - 200, 10, true}, {now - 100, 9, true}};
    check(std::fabs(predict().num("recommended_gb") - 11) < 1e-9 && predict().flag("ready"), "peak or margin");
    s.push_back({now - 50, 2, false, true, 32});
    check(predict().num("recommended_gb") >= 32 * 1.2 * 1.1 && predict().i64("complete_samples") == 3, "OOM must be a censored lower bound");
    p.max_gb = 20;
    check(predict().flag("capped") && predict().num("recommended_gb") == 20, "upper bound not exposed");
    p.max_gb = 0;
    s = {{now - c.window_s - c.stabilization_s - 1, 100, true}};
    check(predict().num("recommended_gb") == 64, "expired history used");
    s = {{now - 10, 1, false}, {now - 20, 2, false}, {now - 30, 3, false}};
    check(!predict().flag("ready") && predict().num("recommended_gb") == 64, "partial runs allowed shrinking");
    s.push_back({now - 1, 100, false});
    check(predict().num("recommended_gb") >= 110 - 1e-9, "live peak did not raise estimate");
    p.tolerance = "low"; c.min_samples = 1; c.stabilization_s = 0;
    s.assign(99, {now - 1, 1, true}); s.push_back({now - 1, 10, true});
    check(predict().num("raw_gb") == 10, "percentile is not load adjusted");
    s = {{now - c.window_s + 1, 100, true}, {now - 1, 1, true}};
    check(predict().num("raw_gb") == 100, "48-hour decay unexpectedly removed a high-load peak");
    c.half_life_s = 3600;
    check(predict().num("raw_gb") == 1, "decay is not applied to percentile");
    c.half_life_s = 60;
    s = {{now - 100000, 1, true}, {now - 100000, 100, true}};
    check(predict().num("raw_gb") == 100, "idle history underflowed to a small percentile");
    p.tolerance = "minimal"; c.stabilization_s = 3600;
    s = {{now - c.window_s - 100, 100, true}, {now - 1, 1, true}};
    check(predict().num("raw_gb") == 100, "one-hour stabilization dropped a peak too soon");
    p.tolerance = "intermediate"; c.stabilization_s = 0;
    s.assign(1000, {now - 1, 1, true}); s.push_back({now - 1, 10, true});
    check(predict().num("raw_gb") == 5, "intermediate tolerance lost half-peak floor");
    Json bad = Json::object(); bad.set("mem_max_gb", Json::number(-1));
    check(memory_policy_read(bad, p) != nullptr, "negative bound accepted");
    std::fprintf(stderr, "  orch memory selftest: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

}  // namespace orch
