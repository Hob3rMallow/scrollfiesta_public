#pragma once

#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>

namespace ann {

std::string history_path(const std::string &workspace, const std::string &line);
struct HistoryDecision {
    std::string workspace, id, field;
};
enum class HistoryUpdate { Done, Busy, Error };
HistoryUpdate history_update_decision(const HistoryDecision &decision, std::string &error);

/* accept.json/review.json are the durable decisions. Line catalogues are derived.
 * Retry their short merge separately from decision saves, without waiting on a lock.
 * On reopening a workspace, replay its saved decisions on this background worker. */
class HistoryDecisionWriter {
public:
    ~HistoryDecisionWriter() { stop(); }
    void start(std::function<void(const std::string &)> error);
    void post(const HistoryDecision &decision);
    void recover(const std::string &workspace);
    void stop();
private:
    void run();
    void scan(const std::string &workspace);
    struct Pending { HistoryDecision decision; std::string error; };
    std::thread thread_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::map<std::string, Pending> pending_;
    std::deque<std::string> recover_;
    std::set<std::string> recovered_;
    std::function<void(const std::string &)> error_;
    bool quit_ = false;
};

int history_selftest(const std::string &scratch);

} // namespace ann
