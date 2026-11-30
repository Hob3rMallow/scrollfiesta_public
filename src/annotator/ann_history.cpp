#include "ann_history.h"
#include "ann_io.h"
#include "../orchestrator/orch_json.h"

#include <algorithm>
#include <chrono>
#include <cstdio>

namespace ann {
using orch::Json;

std::string history_path(const std::string &workspace, const std::string &line)
{
    uint64_t key = 14695981039346656037ull;
    for (unsigned char c : line) { key ^= c; key *= 1099511628211ull; }
    char name[32]; std::snprintf(name, sizeof name, "%016llx.json", (unsigned long long)key);
    return join_path(join_path(workspace, "history"), name);
}

static bool read_json(const std::string &path, Json &doc)
{
    std::string text;
    return read_file(path, text) && !orch::json_parse(text, doc) && doc.type == Json::Object;
}

HistoryUpdate history_update_decision(const HistoryDecision &d, std::string &error)
{
    error.clear();
    if (d.field != "accepted" && d.field != "hidden") {
        error = "Invalid history decision field"; return HistoryUpdate::Error;
    }
    const std::string home = join_path(join_path(d.workspace, "closeups"), d.id);
    const std::string records = join_path(join_path(d.workspace, "history"), "records");
    if (!make_dirs(records)) { error = "Cannot open history records: " + records; return HistoryUpdate::Error; }
    auto acquire = [&](FileLease &lease, const std::string &path) {
        if (lease.open(path, true)) return HistoryUpdate::Done;
        if (lease.contended()) return HistoryUpdate::Busy;
        error = "Cannot lock saved line history: " + path; return HistoryUpdate::Error;
    };
    FileLease request;
    auto result = acquire(request, join_path(records, d.id + ".lock"));
    if (result != HistoryUpdate::Done) return result;
    /* Read the authoritative decision while holding the same request lock used by
     * Python summarize/refresh. Never restore flags from a stale UI snapshot. */
    const bool accepted = d.field == "accepted";
    const std::string source = join_path(home, accepted ? "accept.json" : "review.json");
    Json receipt;
    if (!read_json(source, receipt) || (accepted && receipt.str("id") != d.id)) {
        error = "Cannot read saved decision: " + source; return HistoryUpdate::Error;
    }
    if (!accepted && !receipt.flag("hidden")) return HistoryUpdate::Done;
    Json state;
    if (!read_json(join_path(home, "state.json"), state)) {
        const Json *staged = receipt.get("staged");
        if (accepted && staged && staged->type == Json::Object) state = *staged;
    }
    const std::string primary = state.str("line");
    if (primary.empty() || state.str("id") != d.id) {
        error = "Cannot read decision's source line: " + home; return HistoryUpdate::Error;
    }
    std::set<std::string> lines{primary};
    if (const Json *items = state.get("lines")) for (const auto &line : items->a)
        if (!line.s.empty()) lines.insert(line.s);
    for (const auto &line : lines) {
        const std::string path = history_path(d.workspace, line);
        FileLease lock;
        result = acquire(lock, path.substr(0, path.size() - 5) + ".lock");
        if (result != HistoryUpdate::Done) return result;
        Json doc;
        if (!read_json(path, doc) || doc.str("schema") != "annotator-line-history-v1" || doc.str("line") != line) {
            error = "Cannot read saved line history: " + path; return HistoryUpdate::Error;
        }
        Json *items = doc.get("closeups");
        if (!items || items->type != Json::Array) {
            error = "Invalid saved line history: " + path; return HistoryUpdate::Error;
        }
        bool changed = false, found = false;
        for (auto &item : items->a) if (item.str("id") == d.id) {
            found = true;
            if (!item.flag(d.field.c_str())) { item.set(d.field, Json::boolean(true)); changed = true; }
        }
        if (!found) {
            error = "Saved decision is missing from line history: " + path; return HistoryUpdate::Error;
        }
        if (changed && !write_atomic(path, doc.dump())) {
            error = "Cannot write saved line history: " + path; return HistoryUpdate::Error;
        }
    }
    return HistoryUpdate::Done;
}

static std::string decision_key(const HistoryDecision &d)
{
    return d.workspace + '\n' + d.id + '\n' + d.field;
}

void HistoryDecisionWriter::start(std::function<void(const std::string &)> error)
{
    error_ = std::move(error);
    thread_ = std::thread([this] { run(); });
}

void HistoryDecisionWriter::post(const HistoryDecision &decision)
{
    { std::lock_guard<std::mutex> lock(mutex_); pending_.emplace(decision_key(decision), Pending{decision, ""}); }
    wake_.notify_one();
}

void HistoryDecisionWriter::recover(const std::string &workspace)
{
    if (workspace.empty()) return;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!recovered_.insert(workspace).second) return;
        recover_.push_back(workspace);
    }
    wake_.notify_one();
}

void HistoryDecisionWriter::scan(const std::string &workspace)
{
    const std::string root = join_path(workspace, "closeups");
    for (const auto &id : list_entries(root, "cu*", true)) {
        { std::lock_guard<std::mutex> lock(mutex_); if (quit_) return; }
        const std::string home = join_path(root, id);
        if (file_exists(join_path(home, "accept.json"))) post({workspace, id, "accepted"});
        if (file_exists(join_path(home, "review.json"))) post({workspace, id, "hidden"});
    }
}

void HistoryDecisionWriter::run()
{
    for (;;) {
        std::string workspace;
        std::map<std::string, Pending> batch;
        bool quit;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            if (pending_.empty() && recover_.empty() && !quit_) wake_.wait(lock);
            quit = quit_;
            if (quit) return;
            if (!quit && !recover_.empty()) { workspace = recover_.front(); recover_.pop_front(); }
            batch = pending_;
        }
        /* A busy request never holds up another request. All locks are tried once;
         * partial multi-line publication is idempotent on the next pass. */
        for (const auto &entry : batch) {
            { std::lock_guard<std::mutex> lock(mutex_); if (quit_) return; }
            std::string error;
            const auto status = history_update_decision(entry.second.decision, error);
            bool report = false;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                auto it = pending_.find(entry.first);
                if (it == pending_.end()) continue;
                if (status == HistoryUpdate::Done) pending_.erase(it);
                else if (status == HistoryUpdate::Error && it->second.error != error) {
                    it->second.error = error; report = true;
                }
            }
            if (report && error_) error_(error);
        }
        if (quit) return; // saved sources are replayed next time; never wait for a publisher at exit
        if (!workspace.empty()) scan(workspace);
        std::unique_lock<std::mutex> lock(mutex_);
        if (!quit_ && recover_.empty()) wake_.wait_for(lock, std::chrono::milliseconds(500));
    }
}

void HistoryDecisionWriter::stop()
{
    { std::lock_guard<std::mutex> lock(mutex_); quit_ = true; }
    wake_.notify_one();
    if (thread_.joinable()) thread_.join();
}

int history_selftest(const std::string &scratch)
{
    const std::string ws = join_path(scratch, "decision_history");
    const std::string home = join_path(join_path(ws, "closeups"), "cu_test");
    make_dirs(home); make_dirs(join_path(ws, "history"));
    Json state = Json::object(); state.set("id", Json::string("cu_test")); state.set("line", Json::string("L"));
    Json receipt = Json::object(); receipt.set("id", Json::string("cu_test")); receipt.set("staged", state);
    Json doc = Json::object(); doc.set("schema", Json::string("annotator-line-history-v1")); doc.set("line", Json::string("L"));
    Json items = Json::array(); items.push(state); doc.set("closeups", items);
    int fails = !write_atomic(join_path(home, "state.json"), state.dump());
    fails += !write_atomic(join_path(home, "accept.json"), receipt.dump());
    const std::string path = history_path(ws, "L"), lockpath = path.substr(0, path.size()-5) + ".lock";
    fails += !write_atomic(path, doc.dump());
    HistoryDecision decision{ws, "cu_test", "accepted"}; std::string error;
    FileLease held;
    fails += !held.open(lockpath, true);
    fails += history_update_decision(decision, error) != HistoryUpdate::Busy || !error.empty();
    held.close();
    fails += history_update_decision(decision, error) != HistoryUpdate::Done;
    Json saved; fails += !read_json(path, saved) || !saved.get("closeups") || !saved.get("closeups")->a[0].flag("accepted");
    uint64_t before = 0, size = 0, after = 0;
    file_stamp(path, before, size);
    fails += history_update_decision(decision, error) != HistoryUpdate::Done;
    file_stamp(path, after, size); fails += before != after; // already indexed: no needless durable flush
    fails += !write_atomic(path, "broken");
    fails += history_update_decision(decision, error) != HistoryUpdate::Error || error.empty();
    std::fprintf(stderr, "  ann_history selftest: %s\n", fails ? "FAIL" : "ok");
    return fails;
}
} // namespace ann
