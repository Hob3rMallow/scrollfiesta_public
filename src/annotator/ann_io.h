#ifndef ANN_IO_H
#define ANN_IO_H

/* ann_io -- files and images for the native annotator.
 *
 * Files: whole reads, appends, and atomic replacements (<path>.part moved over
 * the target, retried for about a second while another program holds it open:
 * a retrain reading a stroke log, a virus scan). Images: 8-bit gray TIFF
 * (libtiff; the strips of one file decoded on several threads, each with its own
 * handle), 8-bit gray PNG (zlib; the label masks and valid.png), and the
 * plane-major uint8 .npy layer stacks, read by plane and row range. */

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

struct tiff;                              /* libtiff's TIFF */

namespace ann {

/* one background thread running posted tasks in order. The annotator's file writes go through these: a WriteFile can
 * block for seconds while Windows throttles writers to a cache full of the box's job output (the user's profile of
 * the post-stroke freezes, 2026-10-07), so nothing writes a file on the UI thread. */
class TaskQueue {
public:
    TaskQueue() = default;
    TaskQueue(const TaskQueue &) = delete;
    TaskQueue &operator=(const TaskQueue &) = delete;
    ~TaskQueue();
    void start();
    /* queued when the thread runs; run right here when it does not (not started, or stopped) */
    void post(std::function<void()> f);
    bool post_if_alive(std::function<void()> f);   /* false, f dropped, when the thread does not run */
    void wait_idle();                    /* until nothing is queued or running (never from the queue's own thread) */
    size_t backlog() const;               /* queued + running */
    bool alive() const;
    void stop();                          /* what is queued still runs; then the thread ends */

private:
    void loop();
    std::thread th_;
    mutable std::mutex mu_;
    std::condition_variable cv_, idle_;
    std::deque<std::function<void()>> q_;
    size_t running_ = 0;
    bool quit_ = false, alive_ = false;
};

#ifdef _WIN32
std::wstring widen(const std::string &s);
std::string narrow(const std::wstring &s);
#endif

bool read_file(const std::string &path, std::string &out);
/* exactly n bytes of a file of exactly n bytes into dst: 0; 1 = no such file; -1 = unreadable or another size */
int read_exact(const std::string &path, void *dst, size_t n);
bool write_atomic(const std::string &path, const std::string &data);
/* A byte-range lock shared with Python workspace_lock.locked. Held until destruction. Readers use a
 * shared lease; the publisher takes an exclusive lock after every editor has saved and closed. */
class FileLease {
public:
    FileLease() = default;
    FileLease(const FileLease &) = delete;
    FileLease &operator=(const FileLease &) = delete;
    ~FileLease();
    bool open(const std::string &path, bool exclusive = false);
    bool contended() const { return contended_; }
    void close();
private:
    intptr_t handle_ = -1;
    bool contended_ = false;
};
bool append_file(const std::string &path, const std::string &data);
bool file_exists(const std::string &path);
bool dir_exists(const std::string &path);
/* last-write time (FILETIME ticks) and size; false if unavailable. `missing`
 * distinguishes a missing path from a permissions/sharing/I/O failure. */
bool file_stamp(const std::string &path, uint64_t &mtime, uint64_t &size, bool *missing = nullptr);
/* the time now in the same FILETIME ticks (100 ns since 1601, UTC) */
uint64_t now_filetime();
bool make_dirs(const std::string &path);
/* a rename, retried like write_atomic */
bool move_file(const std::string &from, const std::string &to);
/* names (not paths) of the files in `dir` matching a wildcard pattern such as "*.tif", sorted */
std::vector<std::string> list_dir(const std::string &dir, const std::string &pattern);
/* names (not paths) of the entries of `dir` matching a wildcard pattern ("ex*", "r??"): the folders when `dirs`, else
 * the files; in the order Windows lists them (NTFS: by name), sorted elsewhere */
std::vector<std::string> list_entries(const std::string &dir, const std::string &pattern, bool dirs, bool *complete = nullptr);
bool remove_file(const std::string &path);
void sleep_ms(int ms);
std::string exe_path();                   /* this executable, absolute */
/* a + separator + b. POSIX: every backslash becomes a slash, so the repo-relative fragments written for Windows
 * ("configs\\ink\\x.json") name the same file there */
std::string join_path(const std::string &a, const std::string &b);
std::string file_stem(const std::string &name);
/* 2026-10-07T05:30:12.123456+00:00 (Python's datetime.isoformat in UTC) */
std::string utc_iso();
/* 20261007T053012123456Z (the explorer's cleared/ folder stamp) */
std::string utc_compact();

struct Gray8 {
    int w = 0, h = 0;
    std::vector<uint8_t> px;              /* row-major, w * h */
};

/* libtiff's TIFFOpen for a UTF-8 path (TIFFOpenW on Windows) */
::tiff *tiff_open(const std::string &path, const char *mode);
/* one page, 8-bit, one sample per pixel; strips or tiles, any libtiff codec */
bool tiff_read_gray8(const std::string &path, Gray8 &img, std::string &err, int threads = 8);
/* the rect [x0, x1) x [y0, y1) of such a page (2026-11-05, the close-up review's ORIGINAL: a line's request box): only
 * the strips (tiles) under it are decoded; img is the rect's size, 0 where the rect leaves the page */
bool tiff_read_gray8_rect(const std::string &path, int x0, int y0, int x1, int y1, Gray8 &img, std::string &err, int threads = 8);
/* deflate strips (for tests and tools) */
bool tiff_write_gray8(const std::string &path, const Gray8 &img, std::string &err);
/* 8-bit gray, non-interlaced */
bool png_read_gray8(const std::string &path, Gray8 &img, std::string &err);
/* the same, row by row: header(w, h) once (false aborts), then row(y, px) per decoded row; memory = two rows (a
 * 250 Mpx mask no longer needs two full-size copies) */
bool png_read_gray8_rows(const std::string &path, bool (*header)(void *ctx, int w, int h), void (*row)(void *ctx, int y, const uint8_t *px),
                         void *ctx, std::string &err);
/* the rect [x0, x1) x [y0, y1) of such a PNG, kept as it is decoded (memory = the rect); 0 where it leaves the image */
bool png_read_gray8_rect(const std::string &path, int x0, int y0, int x1, int y1, Gray8 &img, std::string &err);
bool png_encode_gray8(const uint8_t *px, int w, int h, int level, std::string &out);
/* rows produced on demand by fill(y, row) (a mask written from class codes without a full-size copy) */
bool png_encode_gray8_rows(int w, int h, int level, void (*fill)(void *ctx, int y, uint8_t *row), void *ctx, std::string &out);
/* 8-bit RGB (a screenshot of the canvas, for the scripted tests) */
bool png_write_rgb(const std::string &path, const uint8_t *rgb, int w, int h, std::string &err);
bool png_write_gray8(const std::string &path, const uint8_t *px, int w, int h, std::string &err);

/* a .npy of uint8 in C order (the region packs' stack.npy: [depth, rows, cols]) */
class Npy {
public:
    Npy() = default;
    Npy(const Npy &) = delete;
    Npy &operator=(const Npy &) = delete;
    ~Npy();
    bool open(const std::string &path, std::string &err);
    void close();
    bool is_open() const { return file_ != nullptr; }
    const std::vector<size_t> &shape() const { return shape_; }
    /* bytes [offset, offset + n) of the array (not of the file) into dst; safe from several threads */
    bool read(uint64_t offset, size_t n, uint8_t *dst) const;

private:
    void *file_ = nullptr;
    uint64_t data_offset_ = 0;
    std::vector<size_t> shape_;
};

int io_selftest(const std::string &scratch_dir);

}  // namespace ann

#endif
