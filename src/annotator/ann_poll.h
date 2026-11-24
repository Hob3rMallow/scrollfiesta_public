#ifndef ANN_POLL_H
#define ANN_POLL_H

#include "ann_io.h"
#include "../orchestrator/orch_json.h"
#include <map>

namespace ann {

/* Watcher-thread only. Check metadata each scan, but read and parse a history
 * file only when it changes. Missing files and removed directories are tracked
 * too; failed/in-progress writes are retried without dropping a good record. */
class JsonPollCache {
public:
    void begin_scan() { ++scan_; complete_ = true; error_.clear(); }
    std::vector<std::string> directories(const std::string &path, const std::string &pattern)
    {
        bool complete = false;
        auto names = list_entries(path, pattern, true, &complete);
        auto &saved = directories_[path];
        if (complete) saved = std::move(names);
        else { complete_ = false; failed("Cannot list " + path); }
        return saved;
    }
    /* A state record needs its identity. A missing/partial state in an existing
     * request directory is an interrupted publication, not removal of the card. */
    const orch::Json *read(const std::string &path, bool state_record = false)
    {
        Entry &e = entries_[path];
        e.scan = scan_;
        if (!complete_) return e.valid ? &e.json : nullptr;
        uint64_t mt = 0, size = 0;
        bool missing = false;
        if (!file_stamp(path, mt, size, &missing)) {
            if (missing && !state_record) { e = Entry(); e.scan = scan_; return nullptr; }
            failed("Cannot read " + path);
            return e.valid ? &e.json : nullptr;
        }
        if (e.valid && e.mt == mt && e.size == size) return &e.json;
        std::string text;
        orch::Json json;
        ++reads_;
        uint64_t after_mt = 0, after_size = 0;
        if (read_file(path, text) && !orch::json_parse(text, json) && json.type == orch::Json::Object &&
            (!state_record || (!json.str("id").empty() && !json.str("line").empty())) &&
            file_stamp(path, after_mt, after_size) && after_mt == mt && after_size == size) {
            e.mt = mt; e.size = size; e.json = std::move(json); e.valid = true;
        } else failed("Incomplete or unreadable " + path);
        return e.valid ? &e.json : nullptr;
    }
    void end_scan()
    {
        if (!complete_) return;
        for (auto it = entries_.begin(); it != entries_.end();)
            if (it->second.scan != scan_) it = entries_.erase(it); else ++it;
    }
    uint64_t reads() const { return reads_; }
    const std::string &error() const { return error_; }
private:
    void failed(const std::string &error) { if (error_.empty()) error_ = error; }
    struct Entry {
        uint64_t mt = 0, size = 0, scan = 0;
        bool valid = false;
        orch::Json json;
    };
    std::map<std::string, Entry> entries_;
    std::map<std::string, std::vector<std::string>> directories_;
    uint64_t scan_ = 0, reads_ = 0;
    bool complete_ = true;
    std::string error_;
};

} // namespace ann
#endif
