#include "orch_store.h"
#include "orch_proc.h"
#include "orch_sys.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#include <cstring>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <deque>
#include <functional>

namespace orch {

#ifdef _WIN32
static std::string win_error(DWORD e) { return "error " + std::to_string(e); }

bool store_write_atomic(const std::string &path, const std::string &text, std::string &err)
{
    std::wstring tmp = widen(path + ".tmp");
    HANDLE h = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) { err = "cannot create " + path + ".tmp (" + win_error(GetLastError()) + ")"; return false; }
    bool ok = true;
    size_t done = 0;
    while (ok && done < text.size()) {
        DWORD want = (DWORD)std::min<size_t>(text.size() - done, (size_t)1 << 30), wrote = 0;
        ok = WriteFile(h, text.data() + done, want, &wrote, nullptr) && wrote == want;
        done += wrote;
    }
    /* the data reaches the disk before the rename can: without the flush a power loss can keep the rename and lose
     * the data, leaving a zero-filled file (2026-10-08, jobs/273.json) */
    if (ok) ok = FlushFileBuffers(h) != 0;
    DWORD e = ok ? 0 : GetLastError();
    CloseHandle(h);
    if (!ok) { err = "cannot write " + path + ".tmp (" + win_error(e) + ")"; return false; }
    if (!MoveFileExW(tmp.c_str(), widen(path).c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        err = "cannot replace " + path + " (" + win_error(GetLastError()) + ")";
        return false;
    }
    return true;
}

bool store_read(const std::string &path, std::string &out)
{
    out.clear();
    /* every sharing mode: a reader never makes the writer's rename fail */
    HANDLE h = CreateFileW(widen(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    char buf[65536];
    DWORD got = 0;
    bool ok = true;
    while ((ok = ReadFile(h, buf, sizeof buf, &got, nullptr) != 0) && got > 0) out.append(buf, got);
    CloseHandle(h);
    return ok;
}

bool store_append(const std::string &path, const std::string &lines, std::string &err)
{
    HANDLE h = CreateFileW(widen(path).c_str(), FILE_APPEND_DATA | FILE_READ_DATA | SYNCHRONIZE,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) { err = "cannot open " + path + " (" + win_error(GetLastError()) + ")"; return false; }
    std::string out;
    LARGE_INTEGER size{};
    if (GetFileSizeEx(h, &size) && size.QuadPart > 0) {
        LARGE_INTEGER at{};
        at.QuadPart = size.QuadPart - 1;
        char last = '\n';
        DWORD got = 0;
        /* a crash can leave a partial last line or a run of NULs: the new lines start on a line of their own */
        if (SetFilePointerEx(h, at, nullptr, FILE_BEGIN) && ReadFile(h, &last, 1, &got, nullptr) && got == 1 && last != '\n') out = "\n";
    }
    out += lines;
    DWORD wrote = 0;
    bool ok = WriteFile(h, out.data(), (DWORD)out.size(), &wrote, nullptr) && wrote == out.size();
    if (ok) ok = FlushFileBuffers(h) != 0;
    DWORD e = ok ? 0 : GetLastError();
    CloseHandle(h);
    if (!ok) err = "cannot append to " + path + " (" + win_error(e) + ")";
    return ok;
}
#else
static std::string posix_error(int e) { return std::string(std::strerror(e)); }

/* the directory entry of a rename reaches the disk too (a rename is durable once its directory is synced) */
static void sync_parent(const std::string &path)
{
    size_t s = path.find_last_of('/');
    std::string dir = s == std::string::npos ? std::string(".") : s == 0 ? std::string("/") : path.substr(0, s);
    int fd = open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd >= 0) { fsync(fd); close(fd); }
}

static bool write_all(int fd, const char *p, size_t n)
{
    while (n) {
        ssize_t w = write(fd, p, n);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return false;
        p += w;
        n -= (size_t)w;
    }
    return true;
}

bool store_write_atomic(const std::string &path, const std::string &text, std::string &err)
{
    std::string tmp = path + ".tmp";
    int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) { err = "cannot create " + path + ".tmp (" + posix_error(errno) + ")"; return false; }
    /* the data reaches the disk before the rename can (2026-10-08, jobs/273.json: above) */
    bool ok = write_all(fd, text.data(), text.size()) && fsync(fd) == 0;
    int e = ok ? 0 : errno;
    close(fd);
    if (!ok) { err = "cannot write " + path + ".tmp (" + posix_error(e) + ")"; return false; }
    if (rename(tmp.c_str(), path.c_str()) != 0) { err = "cannot replace " + path + " (" + posix_error(errno) + ")"; return false; }
    sync_parent(path);
    return true;
}

bool store_read(const std::string &path, std::string &out)
{
    out.clear();
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    char buf[65536];
    bool ok = true;
    for (;;) {
        ssize_t got = read(fd, buf, sizeof buf);
        if (got < 0 && errno == EINTR) continue;
        if (got < 0) { ok = false; break; }
        if (got == 0) break;
        out.append(buf, (size_t)got);
    }
    close(fd);
    return ok;
}

bool store_append(const std::string &path, const std::string &lines, std::string &err)
{
    int fd = open(path.c_str(), O_RDWR | O_APPEND | O_CREAT | O_CLOEXEC, 0644);
    if (fd < 0) { err = "cannot open " + path + " (" + posix_error(errno) + ")"; return false; }
    std::string out;
    struct stat st;
    if (fstat(fd, &st) == 0 && st.st_size > 0) {
        char last = '\n';
        /* a crash can leave a partial last line or a run of NULs: the new lines start on a line of their own */
        if (pread(fd, &last, 1, st.st_size - 1) == 1 && last != '\n') out = "\n";
    }
    out += lines;
    bool ok = write_all(fd, out.data(), out.size()) && fsync(fd) == 0;
    int e = ok ? 0 : errno;
    close(fd);
    if (!ok) err = "cannot append to " + path + " (" + posix_error(e) + ")";
    return ok;
}
#endif

static void drop_key(Json &o, const std::string &key)
{
    o.o.erase(std::remove_if(o.o.begin(), o.o.end(), [&](const std::pair<std::string, Json> &kv) { return kv.first == key; }), o.o.end());
}

int journal_scan(const std::string &path, size_t keep, JournalScan &out)
{
    out = JournalScan();
    std::string text;
    if (!store_read(path, text)) return sys_exists(path) ? -1 : 0;
    std::deque<Json> recent;
    std::map<int64_t, Json> board;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t nl = text.find('\n', pos);
        size_t end = nl == std::string::npos ? text.size() : nl;
        std::string line = text.substr(pos, end - pos);
        pos = end + 1;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        out.lines++;
        Json e;
        if (line.find('\0') != std::string::npos || json_parse(line, e) || e.type != Json::Object) { out.bad_lines++; continue; }
        out.max_seq = std::max(out.max_seq, e.i64("seq"));
        if (e.str("event") == "board_message") {
            if (const Json *m = e.get("message")) {
                if (m->type == Json::Object && m->i64("id") == e.i64("seq") && m->i64("id") > 0) {
                    // A retried partial journal append can repeat a line. IDs
                    // identify messages even then; keep one copy in ID order.
                    board[m->i64("id")] = *m;
                    if (board.size() > 2000) board.erase(board.begin());
                }
            }
        }
        int64_t job = e.i64("job");
        if (const Json *r = e.get("record")) {
            if (job > 0 && r->type == Json::Object) out.records[job] = *r;
            drop_key(e, "record");
        }
        if (job > 0) {
            out.max_job = std::max(out.max_job, job);
            out.last_event[job] = e;
        }
        recent.push_back(e);
        if (recent.size() > keep) recent.pop_front();
    }
    out.recent.assign(recent.begin(), recent.end());
    for (const auto &kv : board) out.board.push_back(kv.second);
    return 0;
}

/* ---- the writer ------------------------------------------------------------------- */

void Store::start(const std::string &state_dir)
{
    std::lock_guard<std::mutex> lk(mu_);
    if (running_) return;
    dir_ = state_dir;
    stopping_ = false;
    running_ = true;
    thread_ = std::thread([this] { run(); });
}

void Store::stop()
{
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!running_) return;
        stopping_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
    std::lock_guard<std::mutex> lk(mu_);
    running_ = false;
}

bool Store::idle_locked() const
{
    return journal_.empty() && records_.empty() && !state_pending_ && touches_.empty() && archives_.empty();
}

void Store::put_record(int64_t id, const std::string &text)
{
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = records_.find(id);
        double since = it == records_.end() ? now_seconds() : it->second.since;   /* dirty since its first queued write */
        records_[id] = Pending{text, since, 0};
        queued_gen_++;
    }
    cv_.notify_all();
}

void Store::put_journal(const std::string &line)
{
    {
        std::lock_guard<std::mutex> lk(mu_);
        journal_.push_back(Pending{line, now_seconds(), 0});
        queued_gen_++;
    }
    cv_.notify_all();
}

void Store::put_state(const std::string &text)
{
    {
        std::lock_guard<std::mutex> lk(mu_);
        state_ = Pending{text, state_pending_ ? state_.since : now_seconds(), 0};
        state_pending_ = true;
        queued_gen_++;
    }
    cv_.notify_all();
}

void Store::put_archive(int64_t id)
{
    {
        std::lock_guard<std::mutex> lk(mu_);
        archives_.push_back(Pending{std::to_string(id), now_seconds(), 0});
        queued_gen_++;
    }
    cv_.notify_all();
}

void Store::put_touch(const std::string &path)
{
    {
        std::lock_guard<std::mutex> lk(mu_);
        touches_.push_back(Pending{path, now_seconds(), 0});
        queued_gen_++;
    }
    cv_.notify_all();
}

bool Store::drain(double timeout_s)
{
    std::unique_lock<std::mutex> lk(mu_);
    uint64_t target = queued_gen_;
    if (!running_) return written_gen_ >= target;
    return done_cv_.wait_for(lk, std::chrono::milliseconds((long long)(timeout_s * 1000)), [&] { return written_gen_ >= target; });
}

StoreHealth Store::health()
{
    std::lock_guard<std::mutex> lk(mu_);
    StoreHealth h = h_;
    double now = now_seconds(), oldest = 0;
    auto age = [&](double since) { if (since > 0) oldest = std::max(oldest, now - since); };
    for (const Pending &p : journal_) age(p.since);
    for (const auto &kv : records_) age(kv.second.since);
    if (state_pending_) age(state_.since);
    for (const Pending &p : touches_) age(p.since);
    for (const Pending &p : archives_) age(p.since);
    if (inflight_) age(inflight_since_);
    h.backlog = journal_.size() + records_.size() + (state_pending_ ? 1 : 0) + touches_.size() + archives_.size() + inflight_;
    h.oldest_s = oldest;
    if (now - slowest_at_ > 600) { h.slowest_ms = 0; h.slowest_what.clear(); }
    return h;
}

void Store::set_test_delay(double seconds)
{
    std::lock_guard<std::mutex> lk(mu_);
    test_delay_s_ = seconds;
}

void Store::run()
{
    std::unique_lock<std::mutex> lk(mu_);
    double backoff = 0;
    int stop_rounds = 0;
    for (;;) {
        cv_.wait(lk, [&] { return stopping_ || !idle_locked(); });
        if (idle_locked()) break;                          /* stopping, and everything is written */
        std::vector<Pending> journal, touches, archives;
        std::map<int64_t, Pending> records;
        journal.swap(journal_);
        records.swap(records_);
        touches.swap(touches_);
        archives.swap(archives_);
        Pending state;
        bool have_state = state_pending_;
        if (have_state) { state = state_; state_pending_ = false; }
        uint64_t gen = queued_gen_;
        inflight_ = journal.size() + records.size() + (have_state ? 1 : 0) + touches.size() + archives.size();
        inflight_since_ = now_seconds();
        for (const Pending &p : journal) inflight_since_ = std::min(inflight_since_, p.since);
        for (const auto &kv : records) inflight_since_ = std::min(inflight_since_, kv.second.since);
        double delay = test_delay_s_;
        std::string dir = dir_;
        lk.unlock();

        bool all_ok = true;
        std::string last_error, slow_what;
        double last_ms = 0, slow_ms = 0;
        uint64_t writes = 0, failures = 0;
        auto timed = [&](const std::string &what, const std::function<bool(std::string &)> &write) {
            if (delay > 0) sys_sleep(delay);
            double t0 = now_seconds();
            std::string err;
            bool ok = write(err);
            last_ms = (now_seconds() - t0) * 1000 + delay * 1000;
            if (last_ms > slow_ms) { slow_ms = last_ms; slow_what = what; }
            writes++;
            if (!ok) { failures++; last_error = err; all_ok = false; }
            return ok;
        };
        /* the journal first: it is the write-ahead copy of the records written after it */
        std::vector<Pending> journal_failed, touches_failed, archives_failed;
        std::map<int64_t, Pending> records_failed;
        if (!journal.empty()) {
            std::string text;
            for (const Pending &p : journal) { text += p.text; text += '\n'; }
            if (!timed("events.jsonl (" + std::to_string(journal.size()) + " lines)",
                       [&](std::string &err) { return store_append(dir + ORCH_SEP "events.jsonl", text, err); }))
                journal_failed = journal;
        }
        for (auto &kv : records) {
            std::string path = dir + ORCH_SEP "jobs" ORCH_SEP + std::to_string(kv.first) + ".json";
            if (!timed("jobs" ORCH_SEP + std::to_string(kv.first) + ".json", [&](std::string &err) { return store_write_atomic(path, kv.second.text, err); })) {
                kv.second.tries++;
                records_failed[kv.first] = kv.second;
            }
        }
        /* retention: after the records, so a write of the same record queued before the move lands first */
        for (Pending &a : archives) {
            std::string from = dir + ORCH_SEP "jobs" ORCH_SEP + a.text + ".json", to_dir = dir + "_archive" ORCH_SEP "jobs", to = to_dir + ORCH_SEP + a.text + ".json";
            bool ok = timed("archive jobs" ORCH_SEP + a.text + ".json", [&](std::string &err) {
                if (!sys_exists(from)) return true;    /* never written */
                sys_make_dir(dir + "_archive");
                sys_make_dir(to_dir);
                std::string why;
                if (sys_rename(from, to, true, true, why)) return true;
                err = "cannot archive " + from + " (" + why + ")";
                return false;
            });
            if (!ok && ++a.tries < 5) archives_failed.push_back(a);
        }
        bool state_failed = have_state &&
            !timed("orchestrator_state.json", [&](std::string &err) { return store_write_atomic(dir + ORCH_SEP "orchestrator_state.json", state.text, err); });
        for (Pending &t : touches) {
            bool ok = timed(t.text, [&](std::string &err) { return sys_touch(t.text, err); });
            if (!ok && ++t.tries < 5) touches_failed.push_back(t);
        }

        lk.lock();
        /* what failed goes back, behind nothing newer: a record text queued meanwhile wins over the failed one */
        if (!journal_failed.empty()) journal_.insert(journal_.begin(), journal_failed.begin(), journal_failed.end());
        for (auto &kv : records_failed) if (!records_.count(kv.first)) records_[kv.first] = kv.second;
        if (state_failed && !state_pending_) { state_ = state; state_pending_ = true; }
        touches_.insert(touches_.end(), touches_failed.begin(), touches_failed.end());
        archives_.insert(archives_.end(), archives_failed.begin(), archives_failed.end());
        double now = now_seconds();
        h_.writes += writes;
        h_.failures += failures;
        if (!last_error.empty()) h_.last_error = last_error;
        h_.last_ms = last_ms;
        if (now - slowest_at_ > 600 || slow_ms >= h_.slowest_ms) { h_.slowest_ms = slow_ms; h_.slowest_what = slow_what; slowest_at_ = now; }
        size_t queued = journal_.size() + records_.size() + touches_.size();
        if (slow_ms > 2000 && now - last_warned_ > 30) {
            last_warned_ = now;
            std::fprintf(stderr, "[orchestrator] slow disk: %s took %.1f s (%zu writes queued behind it)\n", slow_what.c_str(), slow_ms / 1000, queued);
        }
        if (!all_ok && (last_error != last_failure_ || now - last_fail_warned_ > 30)) {
            last_failure_ = last_error;
            last_fail_warned_ = now;
            std::fprintf(stderr, "[orchestrator] write failed, retrying: %s\n", last_error.c_str());
        }
        inflight_ = 0;
        if (all_ok) written_gen_ = std::max(written_gen_, gen);
        done_cv_.notify_all();
        if (all_ok) { backoff = 0; continue; }
        if (stopping_ && ++stop_rounds > 3) {
            std::fprintf(stderr, "[orchestrator] stopping with %zu writes unwritten: %s\n", queued, last_error.c_str());
            break;
        }
        backoff = std::min(30.0, std::max(0.5, backoff * 2));
        cv_.wait_for(lk, std::chrono::milliseconds((long long)(backoff * 1000)), [&] { return stopping_; });
    }
}

/* ---- selftest -------------------------------------------------------------------- */

int store_selftest()
{
    int fails = 0;
    std::string dir = sys_temp_dir() + "orch_store_selftest_" + std::to_string(sys_pid());
    sys_make_dir(dir);
    std::string err, text;
    {   /* durable replace: the new text, no temp file left */
        std::string p = dir + ORCH_SEP "a.json";
        fails += !store_write_atomic(p, "{\"v\":1}", err) || !store_write_atomic(p, "{\"v\":2}", err);
        fails += !store_read(p, text) || text != "{\"v\":2}";
        fails += sys_exists(p + ".tmp");
    }
    {   /* a torn journal (a partial line, then a NUL run): appends start on their own line; the scan skips the debris,
         * keeps the highest seq and each job's newest record */
        std::string j = dir + ORCH_SEP "events.jsonl";
        std::string torn = "{\"seq\":1,\"job\":4,\"state\":\"queued\",\"event\":\"submitted\",\"record\":{\"id\":4,\"rev\":1}}\n"
                           "{\"seq\":2,\"job\":4,\"state\":\"running\",\"event\":\"started\",\"record\":{\"id\":4,\"rev\":2}}\n"
                           "{\"seq\":3,\"job\":4,\"sta";
        torn += std::string(40, '\0');
        FILE *f = sys_fopen(j, "wb");
        if (f) { std::fwrite(torn.data(), 1, torn.size(), f); std::fclose(f); }
        fails += !store_append(j, "{\"seq\":9,\"job\":7,\"state\":\"queued\",\"event\":\"submitted\"}\n", err);
        JournalScan s;
        fails += journal_scan(j, 100, s) != 0;
        bool ok = s.max_seq == 9 && s.max_job == 7 && s.bad_lines == 1 && s.records.count(4) && s.records[4].i64("rev") == 2 &&
                  s.last_event.count(7) && s.recent.size() == 3 && !s.recent[0].get("record");
        if (!ok) std::fprintf(stderr, "  orch_store journal: max_seq %lld max_job %lld bad %zu records %zu recent %zu\n", (long long)s.max_seq,
                              (long long)s.max_job, s.bad_lines, s.records.size(), s.recent.size());
        fails += !ok;
        JournalScan none;
        fails += journal_scan(dir + ORCH_SEP "missing.jsonl", 10, none) != 0 || none.lines != 0;
        // Board retention is independent of the recent scheduler-event window.
        std::string board_journal = dir + ORCH_SEP "board.jsonl";
        std::string lines;
        for (int n = 1; n <= 2005; n++) {
            Json e = Json::object(), m = Json::object();
            e.set("seq", Json::number(n)); e.set("event", Json::string("board_message"));
            m.set("id", Json::number(n)); m.set("text", Json::string("retention test"));
            e.set("message", m); lines += e.dump() + "\n";
        }
        lines += "{\"seq\":2004,\"event\":\"board_message\",\"message\":{\"id\":2004,\"text\":\"retention test\"}}\n";
        lines += "{\"seq\":2006,\"job\":12,\"event\":\"started\"}\n{\"seq\":";
        fails += !store_write_atomic(board_journal, lines, err);
        JournalScan board;
        fails += journal_scan(board_journal, 1, board) != 0 || board.board.size() != 2000 ||
                 board.board.front().i64("id") != 6 || board.board.back().i64("id") != 2005 || board.recent.size() != 1 || board.bad_lines != 1;
    }
    {   /* the writer: coalesced records, the journal in order, a slow disk seen in health(), retries after a failure */
        std::string sd = dir + ORCH_SEP "state";
        sys_make_dir(sd);
        Store st;
        st.start(sd);
        for (int k = 0; k < 50; k++) st.put_record(3, "{\"k\":" + std::to_string(k) + "}");   /* no jobs\ yet: fails, retried */
        st.put_journal("{\"seq\":1}");
        st.put_journal("{\"seq\":2}");
        StoreHealth h = st.health();
        // Wait for the attempted write, not a fixed scheduling/disk latency. A
        // busy disk can keep the preceding journal flush in flight for >300 ms.
        double retry_deadline = now_seconds() + 10;
        while (h.failures == 0 && now_seconds() < retry_deadline) { sys_sleep(0.01); h = st.health(); }
        if (h.failures == 0 || h.backlog == 0) std::fprintf(stderr, "  orch_store retry setup: failures %llu backlog %zu\n", (unsigned long long)h.failures, h.backlog);
        fails += h.failures == 0 || h.backlog == 0;
        sys_make_dir(sd + ORCH_SEP "jobs");
        fails += !st.drain(30);
        fails += !store_read(sd + ORCH_SEP "jobs" ORCH_SEP "3.json", text) || text != "{\"k\":49}";
        fails += !store_read(sd + ORCH_SEP "events.jsonl", text) || text != "{\"seq\":1}\n{\"seq\":2}\n";
        st.set_test_delay(0.4);
        st.put_record(5, "{}");
        sys_sleep(0.1);
        h = st.health();
        bool lag = h.backlog == 1 && h.oldest_s > 0.05;
        fails += !lag || !st.drain(10) || st.health().slowest_ms < 400 || st.health().backlog != 0;
        if (st.health().slowest_ms < 400 || st.health().backlog != 0)
            std::fprintf(stderr, "  orch_store delay: slowest %.3f ms backlog %zu\n", st.health().slowest_ms, st.health().backlog);
        st.set_test_delay(0);
        st.put_touch(sd + ORCH_SEP "STOP");
        st.put_state("{\"next_id\":12}");
        fails += !st.drain(10) || !sys_exists(sd + ORCH_SEP "STOP");
        fails += !store_read(sd + ORCH_SEP "orchestrator_state.json", text) || text != "{\"next_id\":12}";
        st.put_record(6, "{\"last\":true}");
        st.stop();                                         /* stop writes what is queued */
        fails += !store_read(sd + ORCH_SEP "jobs" ORCH_SEP "6.json", text) || text != "{\"last\":true}";
        if (!lag) std::fprintf(stderr, "  orch_store writer: backlog %zu oldest %.3f s\n", h.backlog, h.oldest_s);
    }
    std::fprintf(stderr, "  orch_store selftest: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

}  // namespace orch
