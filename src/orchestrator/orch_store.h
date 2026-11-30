#ifndef ORCH_STORE_H
#define ORCH_STORE_H

/* orch_store -- the orchestrator's files on disk: durable writes, a writer thread off the scheduler's lock, and the
 * journal scan a restart recovers from.
 *
 * DURABLE WRITES. A file the orchestrator replaces (a job record, the state file, the shim's exit code) is written to
 * a temp file, flushed to the disk, then renamed over the old one with a write-through rename. After a power loss the
 * path holds the old text or the new one, never a zero-filled file: a rename can reach the disk before the data it
 * names does, and on 2026-10-08 jobs/273.json came back as 3,072 NUL bytes.
 *
 * THE WRITER. Store's thread does those writes, so a slow disk delays the files and never the scheduler or the API
 * (2026-10-08: the tick held the scheduler lock through write-through renames that took 13 s each on a saturated D:,
 * and the API stopped answering). Record writes coalesce per job, the newest text winning; journal lines are appended
 * in order and flushed once per batch, before the records of the same batch; the state file is the newest queued. A
 * write that fails (a reader holding the file without delete sharing) is retried with backoff.
 *
 * THE JOURNAL (events.jsonl). One JSON line per event; the lines of a job's key transitions also carry its whole
 * record, so the journal is the records' write-ahead copy. journal_scan finds the newest record of every job, the
 * highest event seq and job id, and the newest events, and skips what a crash leaves (a partial line, a NUL run). */

#include "orch_json.h"

#include <condition_variable>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace orch {

/* text -> path, durably (above); false with err */
bool store_write_atomic(const std::string &path, const std::string &text, std::string &err);
bool store_read(const std::string &path, std::string &out);
/* lines appended to path and flushed; a file whose last byte is not a newline (a torn append) gets one first */
bool store_append(const std::string &path, const std::string &lines, std::string &err);

struct JournalScan {
    int64_t max_seq = 0, max_job = 0;
    size_t lines = 0, bad_lines = 0;
    std::map<int64_t, Json> records;      /* job -> the newest whole record a line carries */
    std::map<int64_t, Json> last_event;   /* job -> its newest event (without the record) */
    std::vector<Json> recent;             /* the newest `keep` events, oldest first, without records */
    std::vector<Json> board;              /* newest 2000 bulletin-board messages, independent of event retention */
};
/* 0 when the journal was read (a missing journal reads as empty); -1 when it exists but cannot be read */
int journal_scan(const std::string &path, size_t keep, JournalScan &out);

struct StoreHealth {
    size_t backlog = 0;                   /* writes queued or in progress */
    double oldest_s = 0;                  /* how long the oldest of them has waited */
    double last_ms = 0;                   /* the latest write */
    double slowest_ms = 0;                /* the slowest write of the last 10 minutes */
    std::string slowest_what;
    uint64_t writes = 0, failures = 0;
    std::string last_error;
};

class Store {
public:
    ~Store() { stop(); }
    void start(const std::string &state_dir);
    void stop();                                          /* writes what is queued, then ends the thread */
    void put_record(int64_t id, const std::string &text);
    void put_journal(const std::string &line);
    void put_state(const std::string &text);
    void put_touch(const std::string &path);              /* create the file unless it exists (a stop file) */
    /* move jobs\<id>.json to <state dir>_archive\jobs (record retention, max_records): after any write of the record
     * queued before it, never deleted; nothing when the record was never written */
    void put_archive(int64_t id);
    bool drain(double timeout_s);                         /* true when everything queued so far is written */
    StoreHealth health();
    void set_test_delay(double seconds);                  /* selftest: every write waits this long first */
private:
    struct Pending { std::string text; double since = 0; int tries = 0; };
    void run();
    bool idle_locked() const;
    std::string dir_;
    std::mutex mu_;
    std::condition_variable cv_, done_cv_;
    std::thread thread_;
    bool running_ = false, stopping_ = false;
    std::vector<Pending> journal_;
    std::map<int64_t, Pending> records_;
    Pending state_;
    bool state_pending_ = false;
    std::vector<Pending> touches_;
    std::vector<Pending> archives_;       /* record ids (as text) to move to <dir>_archive\jobs */
    uint64_t queued_gen_ = 0, written_gen_ = 0;
    size_t inflight_ = 0;
    double inflight_since_ = 0;
    double test_delay_s_ = 0;
    StoreHealth h_;
    double slowest_at_ = 0, last_warned_ = 0, last_fail_warned_ = 0;
    std::string last_failure_;
};

int store_selftest();

}  // namespace orch

#endif
