#include "ann_io.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dirent.h>
#include <fcntl.h>
#include <fnmatch.h>
#include <sys/stat.h>
#include <sys/file.h>
#include <unistd.h>
#include <cerrno>
#include <climits>
#include <ctime>
#endif

#include "tiffio.h"
#include "zlib.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace ann {

FileLease::~FileLease() { close(); }

bool FileLease::open(const std::string &path, bool exclusive)
{
    close();
    contended_ = false;
#ifdef _WIN32
    HANDLE h = CreateFileW(widen(path).c_str(), GENERIC_READ | GENERIC_WRITE,
                          FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        DWORD error = GetLastError();
        contended_ = error == ERROR_LOCK_VIOLATION || error == ERROR_SHARING_VIOLATION;
        return false;
    }
    LARGE_INTEGER size = {};
    DWORD written = 0;
    if (!GetFileSizeEx(h, &size) || (size.QuadPart == 0 && !WriteFile(h, "0", 1, &written, nullptr))) {
        contended_ = GetLastError() == ERROR_LOCK_VIOLATION;
        CloseHandle(h); return false;
    }
    OVERLAPPED ov = {};
    DWORD flags = LOCKFILE_FAIL_IMMEDIATELY | (exclusive ? LOCKFILE_EXCLUSIVE_LOCK : 0);
    if (!LockFileEx(h, flags, 0, 1, 0, &ov)) {
        contended_ = GetLastError() == ERROR_LOCK_VIOLATION;
        CloseHandle(h); return false;
    }
    handle_ = (intptr_t)h;
#else
    int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0666);
    if (fd < 0) return false;
    if (flock(fd, (exclusive ? LOCK_EX : LOCK_SH) | LOCK_NB)) {
        contended_ = errno == EWOULDBLOCK || errno == EAGAIN;
        ::close(fd); return false;
    }
    handle_ = fd;
#endif
    return true;
}

void FileLease::close()
{
    if (handle_ == -1) return;
#ifdef _WIN32
    OVERLAPPED ov = {};
    UnlockFileEx((HANDLE)handle_, 0, 1, 0, &ov);
    CloseHandle((HANDLE)handle_);
#else
    flock((int)handle_, LOCK_UN);
    ::close((int)handle_);
#endif
    handle_ = -1;
}

#ifdef _WIN32
std::wstring widen(const std::string &s)
{
    if (s.empty()) return std::wstring();
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w((size_t)n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), &w[0], n);
    return w;
}

std::string narrow(const std::wstring &w)
{
    if (w.empty()) return std::string();
    int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string s((size_t)n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), &s[0], n, nullptr, nullptr);
    return s;
}
#endif

void sleep_ms(int ms)
{
    if (ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

/* ---- the task queue --------------------------------------------------------------- */

TaskQueue::~TaskQueue() { stop(); }

void TaskQueue::start()
{
    std::lock_guard<std::mutex> lk(mu_);
    if (alive_) return;
    quit_ = false;
    alive_ = true;
    th_ = std::thread([this] { loop(); });
}

void TaskQueue::loop()
{
    for (;;) {
        std::function<void()> f;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [this] { return quit_ || !q_.empty(); });
            if (q_.empty()) return;                       /* quit, and everything queued has run */
            f = std::move(q_.front());
            q_.pop_front();
            running_++;
        }
        f();
        f = nullptr;                                      /* captures released before the queue looks idle */
        {
            std::lock_guard<std::mutex> lk(mu_);
            running_--;
            if (q_.empty() && !running_) idle_.notify_all();
        }
    }
}

void TaskQueue::post(std::function<void()> f)
{
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (alive_) {
            q_.push_back(std::move(f));
            cv_.notify_one();
            return;
        }
    }
    f();
}

bool TaskQueue::post_if_alive(std::function<void()> f)
{
    std::lock_guard<std::mutex> lk(mu_);
    if (!alive_ || quit_) return false;
    q_.push_back(std::move(f));
    cv_.notify_one();
    return true;
}

void TaskQueue::wait_idle()
{
    std::unique_lock<std::mutex> lk(mu_);
    if (!alive_ || th_.get_id() == std::this_thread::get_id()) return;
    idle_.wait(lk, [this] { return q_.empty() && !running_; });
}

size_t TaskQueue::backlog() const
{
    std::lock_guard<std::mutex> lk(mu_);
    return q_.size() + running_;
}

bool TaskQueue::alive() const
{
    std::lock_guard<std::mutex> lk(mu_);
    return alive_;
}

void TaskQueue::stop()
{
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!alive_) return;
        quit_ = true;
    }
    cv_.notify_all();
    if (th_.get_id() == std::this_thread::get_id()) th_.detach();   /* never joins itself */
    else if (th_.joinable()) th_.join();
    std::lock_guard<std::mutex> lk(mu_);
    alive_ = false;
}

#ifdef _WIN32
bool read_file(const std::string &path, std::string &out)
{
    out.clear();
    HANDLE h = CreateFileW(widen(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER size;
    bool ok = GetFileSizeEx(h, &size) != 0;
    if (ok) {
        out.resize((size_t)size.QuadPart);
        size_t done = 0;
        while (ok && done < out.size()) {
            DWORD want = (DWORD)std::min<size_t>(out.size() - done, 64u << 20), got = 0;
            ok = ReadFile(h, &out[done], want, &got, nullptr) && got > 0;
            done += got;
        }
    }
    CloseHandle(h);
    if (!ok) out.clear();
    return ok;
}

int read_exact(const std::string &path, void *dst, size_t n)
{
    HANDLE h = CreateFileW(widen(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                           OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        const DWORD e = GetLastError();
        return e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND ? 1 : -1;
    }
    LARGE_INTEGER size;
    bool ok = GetFileSizeEx(h, &size) != 0 && (uint64_t)size.QuadPart == (uint64_t)n;
    size_t done = 0;
    while (ok && done < n) {
        DWORD want = (DWORD)std::min<size_t>(n - done, 64u << 20), got = 0;
        ok = ReadFile(h, (char *)dst + done, want, &got, nullptr) && got > 0;
        done += got;
    }
    CloseHandle(h);
    return ok ? 0 : -1;
}

static bool write_whole(const std::wstring &path, const std::string &data, DWORD disposition, DWORD access)
{
    HANDLE h = CreateFileW(path.c_str(), access, FILE_SHARE_READ, nullptr, disposition, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    size_t done = 0;
    bool ok = true;
    while (ok && done < data.size()) {
        DWORD want = (DWORD)std::min<size_t>(data.size() - done, 64u << 20), put = 0;
        ok = WriteFile(h, data.data() + done, want, &put, nullptr) && put == want;
        done += put;
    }
    CloseHandle(h);
    return ok;
}

bool write_atomic(const std::string &path, const std::string &data)
{
    std::wstring target = widen(path), part = widen(path + ".part");
    if (!write_whole(part, data, CREATE_ALWAYS, GENERIC_WRITE)) { DeleteFileW(part.c_str()); return false; }
    for (int i = 0; i < 40; i++) {                        /* ~1 s: Windows refuses while the target is open elsewhere */
        if (MoveFileExW(part.c_str(), target.c_str(), MOVEFILE_REPLACE_EXISTING)) return true;
        Sleep(25);
    }
    DeleteFileW(part.c_str());
    return false;
}

bool append_file(const std::string &path, const std::string &data)
{
    return write_whole(widen(path), data, OPEN_ALWAYS, FILE_APPEND_DATA);
}

bool file_exists(const std::string &path)
{
    DWORD a = GetFileAttributesW(widen(path).c_str());
    return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY);
}

bool dir_exists(const std::string &path)
{
    DWORD a = GetFileAttributesW(widen(path).c_str());
    return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY);
}

bool file_stamp(const std::string &path, uint64_t &mtime, uint64_t &size, bool *missing)
{
    if (missing) *missing = false;
    WIN32_FILE_ATTRIBUTE_DATA d;
    if (!GetFileAttributesExW(widen(path).c_str(), GetFileExInfoStandard, &d)) {
        DWORD error = GetLastError();
        if (missing) *missing = error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND;
        mtime = size = 0; return false;
    }
    mtime = ((uint64_t)d.ftLastWriteTime.dwHighDateTime << 32) | d.ftLastWriteTime.dwLowDateTime;
    size = ((uint64_t)d.nFileSizeHigh << 32) | d.nFileSizeLow;
    return true;
}

uint64_t now_filetime()
{
    FILETIME now;
    GetSystemTimeAsFileTime(&now);
    return ((uint64_t)now.dwHighDateTime << 32) | now.dwLowDateTime;
}

bool make_dirs(const std::string &path)
{
    if (path.empty() || dir_exists(path)) return true;
    size_t slash = path.find_last_of("\\/");
    if (slash != std::string::npos && slash > 2 && !make_dirs(path.substr(0, slash))) return false;
    return CreateDirectoryW(widen(path).c_str(), nullptr) || GetLastError() == ERROR_ALREADY_EXISTS;
}

bool move_file(const std::string &from, const std::string &to)
{
    for (int i = 0; i < 40; i++) {
        if (MoveFileExW(widen(from).c_str(), widen(to).c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_COPY_ALLOWED)) return true;
        Sleep(25);
    }
    return false;
}

std::vector<std::string> list_dir(const std::string &dir, const std::string &pattern)
{
    std::vector<std::string> out;
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW(widen(join_path(dir, pattern)).c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) return out;
    do {
        if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) out.push_back(narrow(fd.cFileName));
    } while (FindNextFileW(h, &fd));
    FindClose(h);
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<std::string> list_entries(const std::string &dir, const std::string &pattern, bool dirs, bool *complete)
{
    if (complete) *complete = true;
    std::vector<std::string> out;
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW(widen(join_path(dir, pattern)).c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) {
        DWORD error = GetLastError();
        if (complete) *complete = error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND;
        return out;
    }
    do {
        bool is_dir = (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0;
        std::string n = narrow(fd.cFileName);
        if (is_dir == dirs && n != "." && n != "..") out.push_back(n);
    } while (FindNextFileW(h, &fd));
    if (complete) *complete = GetLastError() == ERROR_NO_MORE_FILES;
    FindClose(h);
    return out;
}

bool remove_file(const std::string &path)
{
    return DeleteFileW(widen(path).c_str()) != 0;
}

std::string exe_path()
{
    wchar_t buf[MAX_PATH * 4];
    DWORD n = GetModuleFileNameW(nullptr, buf, (DWORD)(sizeof buf / sizeof buf[0]));
    return narrow(std::wstring(buf, n));
}

std::string join_path(const std::string &a, const std::string &b)
{
    if (a.empty()) return b;
    char last = a.back();
    return last == '\\' || last == '/' ? a + b : a + "\\" + b;
}

::tiff *tiff_open(const std::string &path, const char *mode)
{
    return TIFFOpenW(widen(path).c_str(), mode);
}
#else
/* ---- POSIX (the toolchain port, 2026-10-13): the same files through open/read/rename; no sharing modes to ask for --- */

static bool write_whole(const std::string &path, const std::string &data, int flags)
{
    int fd = open(path.c_str(), flags | O_WRONLY | O_CREAT | O_CLOEXEC, 0644);
    if (fd < 0) return false;
    size_t done = 0;
    bool ok = true;
    while (ok && done < data.size()) {
        ssize_t put = write(fd, data.data() + done, data.size() - done);
        if (put < 0 && errno == EINTR) continue;
        ok = put > 0;
        if (ok) done += (size_t)put;
    }
    close(fd);
    return ok;
}

bool read_file(const std::string &path, std::string &out)
{
    out.clear();
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    struct stat st;
    bool ok = fstat(fd, &st) == 0 && S_ISREG(st.st_mode);
    if (ok) {
        out.resize((size_t)st.st_size);
        size_t done = 0;
        while (ok && done < out.size()) {
            ssize_t got = read(fd, &out[done], out.size() - done);
            if (got < 0 && errno == EINTR) continue;
            ok = got > 0;
            if (ok) done += (size_t)got;
        }
    }
    close(fd);
    if (!ok) out.clear();
    return ok;
}

int read_exact(const std::string &path, void *dst, size_t n)
{
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return errno == ENOENT || errno == ENOTDIR ? 1 : -1;
    struct stat st;
    bool ok = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && (uint64_t)st.st_size == (uint64_t)n;
    size_t done = 0;
    while (ok && done < n) {
        ssize_t got = read(fd, (char *)dst + done, n - done);
        if (got < 0 && errno == EINTR) continue;
        ok = got > 0;
        if (ok) done += (size_t)got;
    }
    close(fd);
    return ok ? 0 : -1;
}

bool write_atomic(const std::string &path, const std::string &data)
{
    std::string part = path + ".part";
    if (!write_whole(part, data, O_TRUNC)) { unlink(part.c_str()); return false; }
    if (rename(part.c_str(), path.c_str()) == 0) return true;
    unlink(part.c_str());
    return false;
}

bool append_file(const std::string &path, const std::string &data)
{
    return write_whole(path, data, O_APPEND);
}

bool file_exists(const std::string &path)
{
    struct stat st;
    return stat(path.c_str(), &st) == 0 && !S_ISDIR(st.st_mode);
}

bool dir_exists(const std::string &path)
{
    struct stat st;
    return stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

bool file_stamp(const std::string &path, uint64_t &mtime, uint64_t &size, bool *missing)
{
    if (missing) *missing = false;
    struct stat st;
    if (stat(path.c_str(), &st) != 0) {
        if (missing) *missing = errno == ENOENT;
        mtime = size = 0; return false;
    }
    /* in FILETIME ticks (100 ns since 1601), as on Windows */
    mtime = ((uint64_t)st.st_mtim.tv_sec + 11644473600ull) * 10000000ull + (uint64_t)st.st_mtim.tv_nsec / 100;
    size = (uint64_t)st.st_size;
    return true;
}

uint64_t now_filetime()
{
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return ((uint64_t)ts.tv_sec + 11644473600ull) * 10000000ull + (uint64_t)ts.tv_nsec / 100;
}

bool make_dirs(const std::string &path)
{
    if (path.empty() || dir_exists(path)) return true;
    size_t slash = path.find_last_of('/');
    if (slash != std::string::npos && slash > 0 && !make_dirs(path.substr(0, slash))) return false;
    return mkdir(path.c_str(), 0777) == 0 || errno == EEXIST;
}

bool move_file(const std::string &from, const std::string &to)
{
    if (rename(from.c_str(), to.c_str()) == 0) return true;
    if (errno != EXDEV) return false;
    std::string data;                                     /* across file systems: a copy, then the source goes */
    if (!read_file(from, data) || !write_atomic(to, data)) return false;
    unlink(from.c_str());
    return true;
}

static std::vector<std::string> list_matching(const std::string &dir, const std::string &pattern, bool dirs, bool *complete = nullptr)
{
    if (complete) *complete = true;
    std::vector<std::string> out;
    DIR *d = opendir(dir.c_str());
    if (!d) { if (complete) *complete = errno == ENOENT; return out; }
    for (;;) {
        errno = 0;
        struct dirent *e = readdir(d);
        if (!e) { if (complete && errno) *complete = false; break; }
        std::string n = e->d_name;
        if (n == "." || n == ".." || fnmatch(pattern.c_str(), n.c_str(), 0) != 0) continue;
        struct stat st;
        if (stat((dir + "/" + n).c_str(), &st) != 0) {
            if (complete && errno != ENOENT) *complete = false;
            continue;
        }
        if (S_ISDIR(st.st_mode) != dirs) continue;
        out.push_back(n);
    }
    closedir(d);
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<std::string> list_dir(const std::string &dir, const std::string &pattern)
{
    return list_matching(dir, pattern, false);
}

std::vector<std::string> list_entries(const std::string &dir, const std::string &pattern, bool dirs, bool *complete)
{
    return list_matching(dir, pattern, dirs, complete);
}

bool remove_file(const std::string &path)
{
    return unlink(path.c_str()) == 0;
}

std::string exe_path()
{
    char buf[PATH_MAX];
    ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
    return n > 0 ? std::string(buf, (size_t)n) : std::string();
}

std::string join_path(const std::string &a, const std::string &b)
{
    std::string x = a, y = b;
    std::replace(x.begin(), x.end(), '\\', '/');
    std::replace(y.begin(), y.end(), '\\', '/');
    if (x.empty()) return y;
    return x.back() == '/' ? x + y : x + "/" + y;
}

::tiff *tiff_open(const std::string &path, const char *mode)
{
    return TIFFOpen(path.c_str(), mode);
}
#endif

std::string file_stem(const std::string &name)
{
    size_t slash = name.find_last_of("\\/");
    std::string base = slash == std::string::npos ? name : name.substr(slash + 1);
    size_t dot = base.find_last_of('.');
    return dot == std::string::npos ? base : base.substr(0, dot);
}

struct UtcParts { int year = 0, month = 0, day = 0, hour = 0, minute = 0, second = 0, micro = 0; };

static UtcParts utc_parts()
{
    UtcParts u;
#ifdef _WIN32
    FILETIME ft;
    GetSystemTimePreciseAsFileTime(&ft);
    uint64_t ticks = ((uint64_t)ft.dwHighDateTime << 32) | ft.dwLowDateTime;
    SYSTEMTIME st;
    FileTimeToSystemTime(&ft, &st);
    u.year = st.wYear; u.month = st.wMonth; u.day = st.wDay; u.hour = st.wHour; u.minute = st.wMinute; u.second = st.wSecond;
    u.micro = (int)((ticks / 10) % 1000000);
#else
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    time_t t = ts.tv_sec;
    struct tm g;
    gmtime_r(&t, &g);
    u.year = g.tm_year + 1900; u.month = g.tm_mon + 1; u.day = g.tm_mday; u.hour = g.tm_hour; u.minute = g.tm_min; u.second = g.tm_sec;
    u.micro = (int)(ts.tv_nsec / 1000);
#endif
    return u;
}

std::string utc_iso()
{
    UtcParts u = utc_parts();
    char b[48];
    std::snprintf(b, sizeof b, "%04d-%02d-%02dT%02d:%02d:%02d.%06d+00:00", u.year, u.month, u.day, u.hour, u.minute, u.second, u.micro);
    return b;
}

std::string utc_compact()
{
    UtcParts u = utc_parts();
    char b[48];
    std::snprintf(b, sizeof b, "%04d%02d%02dT%02d%02d%02d%06dZ", u.year, u.month, u.day, u.hour, u.minute, u.second, u.micro);
    return b;
}

/* ---- TIFF ---------------------------------------------------------------------- */

static void tiff_quiet()
{
    static bool once = false;
    if (!once) { TIFFSetWarningHandler(nullptr); TIFFSetErrorHandler(nullptr); once = true; }
}

bool tiff_read_gray8(const std::string &path, Gray8 &img, std::string &err, int threads)
{
    tiff_quiet();
    img = Gray8();
    TIFF *t = tiff_open(path, "r");
    if (!t) { err = "cannot open " + path; return false; }
    uint32_t w = 0, h = 0, rps = 0;
    uint16_t bps = 8, spp = 1;
    TIFFGetField(t, TIFFTAG_IMAGEWIDTH, &w);
    TIFFGetField(t, TIFFTAG_IMAGELENGTH, &h);
    TIFFGetFieldDefaulted(t, TIFFTAG_BITSPERSAMPLE, &bps);
    TIFFGetFieldDefaulted(t, TIFFTAG_SAMPLESPERPIXEL, &spp);
    if (bps != 8 || spp != 1 || !w || !h) {
        TIFFClose(t);
        err = path + ": not an 8-bit one-sample image";
        return false;
    }
    img.w = (int)w;
    img.h = (int)h;
    img.px.assign((size_t)w * h, 0);
    if (TIFFIsTiled(t)) {                                 /* rare here: read serially */
        uint32_t tw = 0, th = 0;
        TIFFGetField(t, TIFFTAG_TILEWIDTH, &tw);
        TIFFGetField(t, TIFFTAG_TILELENGTH, &th);
        std::vector<uint8_t> tile((size_t)tw * th);
        bool ok = tw && th;
        for (uint32_t y = 0; ok && y < h; y += th)
            for (uint32_t x = 0; ok && x < w; x += tw) {
                ok = TIFFReadTile(t, tile.data(), x, y, 0, 0) >= 0;
                for (uint32_t r = 0; ok && r < th && y + r < h; r++)
                    std::memcpy(&img.px[(size_t)(y + r) * w + x], &tile[(size_t)r * tw], std::min(tw, w - x));
            }
        TIFFClose(t);
        if (!ok) { err = path + ": tile read failed"; img = Gray8(); }
        return ok;
    }
    TIFFGetFieldDefaulted(t, TIFFTAG_ROWSPERSTRIP, &rps);
    if (!rps || rps > h) rps = h;
    uint32_t ns = TIFFNumberOfStrips(t);
    TIFFClose(t);
    int nt = std::max(1, std::min<int>(threads, (int)ns));
    std::atomic<bool> ok{true};
    std::vector<std::thread> pool;
    for (int k = 0; k < nt; k++) {
        pool.emplace_back([&, k] {
            TIFF *u = tiff_open(path, "r");
            if (!u) { ok = false; return; }
            uint32_t s0 = (uint32_t)((uint64_t)ns * k / nt), s1 = (uint32_t)((uint64_t)ns * (k + 1) / nt);
            for (uint32_t s = s0; s < s1 && ok; s++) {
                uint32_t row0 = s * rps;
                if (row0 >= h) break;
                uint32_t rows = std::min(rps, h - row0);
                if (TIFFReadEncodedStrip(u, s, &img.px[(size_t)row0 * w], (tmsize_t)rows * w) < 0) ok = false;
            }
            TIFFClose(u);
        });
    }
    for (auto &th : pool) th.join();
    if (!ok) { err = path + ": strip decode failed"; img = Gray8(); return false; }
    return true;
}

bool tiff_read_gray8_rect(const std::string &path, int x0, int y0, int x1, int y1, Gray8 &img, std::string &err, int threads)
{
    tiff_quiet();
    img = Gray8();
    if (x1 <= x0 || y1 <= y0) { err = path + ": an empty rect"; return false; }
    TIFF *t = tiff_open(path, "r");
    if (!t) { err = "cannot open " + path; return false; }
    uint32_t w = 0, h = 0, rps = 0;
    uint16_t bps = 8, spp = 1;
    TIFFGetField(t, TIFFTAG_IMAGEWIDTH, &w);
    TIFFGetField(t, TIFFTAG_IMAGELENGTH, &h);
    TIFFGetFieldDefaulted(t, TIFFTAG_BITSPERSAMPLE, &bps);
    TIFFGetFieldDefaulted(t, TIFFTAG_SAMPLESPERPIXEL, &spp);
    if (bps != 8 || spp != 1 || !w || !h) {
        TIFFClose(t);
        err = path + ": not an 8-bit one-sample image";
        return false;
    }
    const int ow = x1 - x0, oh = y1 - y0;
    img.w = ow;
    img.h = oh;
    img.px.assign((size_t)ow * oh, 0);
    /* the part of the rect on the page */
    const int ax = std::max(0, x0), bx = std::min((int)w, x1), ay = std::max(0, y0), by = std::min((int)h, y1);
    if (ax >= bx || ay >= by) { TIFFClose(t); return true; }
    if (TIFFIsTiled(t)) {                                 /* rare here: the tiles under the rect, serially */
        uint32_t tw = 0, th = 0;
        TIFFGetField(t, TIFFTAG_TILEWIDTH, &tw);
        TIFFGetField(t, TIFFTAG_TILELENGTH, &th);
        std::vector<uint8_t> tile((size_t)tw * th);
        bool ok = tw && th;
        for (uint32_t ty = ok ? (uint32_t)ay / th * th : 0; ok && ty < (uint32_t)by; ty += th)
            for (uint32_t tx = (uint32_t)ax / tw * tw; ok && tx < (uint32_t)bx; tx += tw) {
                ok = TIFFReadTile(t, tile.data(), tx, ty, 0, 0) >= 0;
                for (uint32_t r = 0; ok && r < th; r++) {
                    const int y = (int)(ty + r);
                    if (y < ay || y >= by) continue;
                    const int c0 = std::max(ax, (int)tx), c1 = std::min(bx, (int)(tx + tw));
                    if (c0 < c1) std::memcpy(&img.px[(size_t)(y - y0) * ow + (c0 - x0)], &tile[(size_t)r * tw + (c0 - (int)tx)], (size_t)(c1 - c0));
                }
            }
        TIFFClose(t);
        if (!ok) { err = path + ": tile read failed"; img = Gray8(); }
        return ok;
    }
    TIFFGetFieldDefaulted(t, TIFFTAG_ROWSPERSTRIP, &rps);
    if (!rps || rps > h) rps = h;
    const uint32_t s_first = (uint32_t)ay / rps, s_last = (uint32_t)(by - 1) / rps, ns = s_last - s_first + 1;
    TIFFClose(t);
    int nt = std::max(1, std::min<int>(threads, (int)ns));
    std::atomic<bool> ok{true};
    std::vector<std::thread> pool;
    for (int k = 0; k < nt; k++) {
        pool.emplace_back([&, k] {
            TIFF *u = tiff_open(path, "r");
            if (!u) { ok = false; return; }
            std::vector<uint8_t> strip((size_t)rps * w);
            const uint32_t s0 = s_first + (uint32_t)((uint64_t)ns * k / nt), s1 = s_first + (uint32_t)((uint64_t)ns * (k + 1) / nt);
            for (uint32_t s = s0; s < s1 && ok; s++) {
                const uint32_t row0 = s * rps;
                if (row0 >= h) break;
                const uint32_t rows = std::min(rps, h - row0);
                if (TIFFReadEncodedStrip(u, s, strip.data(), (tmsize_t)rows * w) < 0) { ok = false; break; }
                for (uint32_t r = 0; r < rows; r++) {
                    const int y = (int)(row0 + r);
                    if (y < ay || y >= by) continue;
                    std::memcpy(&img.px[(size_t)(y - y0) * ow + (ax - x0)], &strip[(size_t)r * w + ax], (size_t)(bx - ax));
                }
            }
            TIFFClose(u);
        });
    }
    for (auto &th : pool) th.join();
    if (!ok) { err = path + ": strip decode failed"; img = Gray8(); return false; }
    return true;
}

bool tiff_write_gray8(const std::string &path, const Gray8 &img, std::string &err)
{
    tiff_quiet();
    TIFF *t = tiff_open(path, "w");
    if (!t) { err = "cannot create " + path; return false; }
    const uint32_t rps = 16;
    TIFFSetField(t, TIFFTAG_IMAGEWIDTH, (uint32_t)img.w);
    TIFFSetField(t, TIFFTAG_IMAGELENGTH, (uint32_t)img.h);
    TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, 8);
    TIFFSetField(t, TIFFTAG_SAMPLESPERPIXEL, 1);
    TIFFSetField(t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
    TIFFSetField(t, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
    TIFFSetField(t, TIFFTAG_COMPRESSION, COMPRESSION_ADOBE_DEFLATE);
    TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, rps);
    bool ok = true;
    for (uint32_t s = 0, row = 0; ok && row < (uint32_t)img.h; s++, row += rps) {
        uint32_t rows = std::min(rps, (uint32_t)img.h - row);
        ok = TIFFWriteEncodedStrip(t, s, (void *)&img.px[(size_t)row * img.w], (tmsize_t)rows * img.w) >= 0;
    }
    TIFFClose(t);
    if (!ok) err = path + ": strip write failed";
    return ok;
}

/* ---- PNG (8-bit gray) ---------------------------------------------------------- */

static uint32_t be32(const unsigned char *p) { return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3]; }

static void put32(std::string &s, uint32_t v)
{
    s += (char)(v >> 24); s += (char)(v >> 16); s += (char)(v >> 8); s += (char)v;
}

static void chunk(std::string &out, const char *type, const std::string &data)
{
    put32(out, (uint32_t)data.size());
    size_t at = out.size();
    out.append(type, 4);
    out += data;
    uLong crc = crc32(0L, (const Bytef *)&out[at], (uInt)(4 + data.size()));
    put32(out, (uint32_t)crc);
}

static int paeth(int a, int b, int c)
{
    int p = a + b - c, pa = std::abs(p - a), pb = std::abs(p - b), pc = std::abs(p - c);
    return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
}

bool png_read_gray8_rows(const std::string &path, bool (*header)(void *ctx, int w, int h), void (*row)(void *ctx, int y, const uint8_t *px),
                         void *ctx, std::string &err)
{
    std::string f;
    if (!read_file(path, f)) { err = "cannot read " + path; return false; }
    static const unsigned char sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    if (f.size() < 8 || std::memcmp(f.data(), sig, 8) != 0) { err = path + ": not a PNG"; return false; }
    const unsigned char *p = (const unsigned char *)f.data();
    uint32_t w = 0, h = 0;
    bool header_seen = false;
    std::vector<std::pair<size_t, uint32_t>> idat;        /* (offset, length) of each IDAT chunk */
    for (size_t at = 8; at + 12 <= f.size();) {
        uint32_t len = be32(p + at);
        if (at + 12 + (size_t)len > f.size()) { err = path + ": truncated chunk"; return false; }
        const char *type = (const char *)p + at + 4;
        if (!std::memcmp(type, "IHDR", 4)) {
            const unsigned char *data = p + at + 8;
            if (len < 13) { err = path + ": bad IHDR"; return false; }
            w = be32(data);
            h = be32(data + 4);
            if (data[8] != 8 || data[9] != 0 || data[12] != 0) { err = path + ": only 8-bit gray, non-interlaced PNGs"; return false; }
            header_seen = true;
        } else if (!std::memcmp(type, "IDAT", 4)) {
            idat.push_back({at + 8, len});
        } else if (!std::memcmp(type, "IEND", 4)) {
            break;
        }
        at += 12 + (size_t)len;
    }
    if (!header_seen || !w || !h) { err = path + ": no image header"; return false; }
    if (!header(ctx, (int)w, (int)h)) { err = path + ": refused by the reader"; return false; }
    z_stream z;
    std::memset(&z, 0, sizeof z);
    if (inflateInit(&z) != Z_OK) { err = "inflateInit"; return false; }
    std::vector<uint8_t> raw((size_t)w + 1), cur(w, 0), prev(w, 0);
    size_t chunk = 0, filled = 0;
    bool ok = true;
    for (uint32_t y = 0; y < h && ok; y++) {
        filled = 0;
        while (filled < raw.size() && ok) {               /* one filtered row: 1 + w bytes */
            if (z.avail_in == 0 && chunk < idat.size()) {
                z.next_in = (Bytef *)(p + idat[chunk].first);
                z.avail_in = idat[chunk].second;
                chunk++;
            }
            z.next_out = raw.data() + filled;
            z.avail_out = (uInt)(raw.size() - filled);
            int rc = inflate(&z, Z_NO_FLUSH);
            filled = raw.size() - z.avail_out;
            if (rc == Z_STREAM_END && filled < raw.size()) ok = false;
            else if (rc != Z_OK && rc != Z_STREAM_END && rc != Z_BUF_ERROR) ok = false;
            else if (rc == Z_BUF_ERROR && z.avail_in == 0 && chunk >= idat.size()) ok = false;
        }
        if (!ok) break;
        const uint8_t *src = raw.data() + 1;
        switch (raw[0]) {
        case 0: std::memcpy(cur.data(), src, w); break;
        case 1: cur[0] = src[0]; for (uint32_t x = 1; x < w; x++) cur[x] = (uint8_t)(src[x] + cur[x - 1]); break;
        case 2: for (uint32_t x = 0; x < w; x++) cur[x] = (uint8_t)(src[x] + prev[x]); break;
        case 3:
            cur[0] = (uint8_t)(src[0] + prev[0] / 2);
            for (uint32_t x = 1; x < w; x++) cur[x] = (uint8_t)(src[x] + (cur[x - 1] + prev[x]) / 2);
            break;
        case 4:
            cur[0] = (uint8_t)(src[0] + paeth(0, prev[0], 0));
            for (uint32_t x = 1; x < w; x++) cur[x] = (uint8_t)(src[x] + paeth(cur[x - 1], prev[x], prev[x - 1]));
            break;
        default: ok = false; break;
        }
        if (!ok) break;
        row(ctx, (int)y, cur.data());
        cur.swap(prev);
    }
    inflateEnd(&z);
    if (!ok) { err = path + ": short or corrupt image data"; return false; }
    return true;
}

struct GrayRows { Gray8 *img; };

static bool gray_header(void *ctx, int w, int h)
{
    Gray8 *g = ((GrayRows *)ctx)->img;
    g->w = w;
    g->h = h;
    g->px.assign((size_t)w * h, 0);
    return true;
}

static void gray_row(void *ctx, int y, const uint8_t *px)
{
    Gray8 *g = ((GrayRows *)ctx)->img;
    std::memcpy(&g->px[(size_t)y * g->w], px, (size_t)g->w);
}

struct PngRect { int x0, y0, x1, y1, w; Gray8 *img; };
static bool png_rect_header(void *c, int w, int)
{
    static_cast<PngRect *>(c)->w = w;
    return true;
}
static void png_rect_row(void *c, int y, const uint8_t *px)
{
    const PngRect &r = *static_cast<PngRect *>(c);
    if (y < r.y0 || y >= r.y1) return;
    const int ax = std::max(0, r.x0), bx = std::min(r.w, r.x1);
    if (ax < bx) std::memcpy(&r.img->px[(size_t)(y - r.y0) * (size_t)(r.x1 - r.x0) + (size_t)(ax - r.x0)], px + ax, (size_t)(bx - ax));
}

bool png_read_gray8_rect(const std::string &path, int x0, int y0, int x1, int y1, Gray8 &img, std::string &err)
{
    img = Gray8();
    if (x1 <= x0 || y1 <= y0) { err = path + ": an empty rect"; return false; }
    img.w = x1 - x0;
    img.h = y1 - y0;
    img.px.assign((size_t)img.w * img.h, 0);
    PngRect r{x0, y0, x1, y1, 0, &img};
    if (!png_read_gray8_rows(path, png_rect_header, png_rect_row, &r, err)) { img = Gray8(); return false; }
    return true;
}

bool png_read_gray8(const std::string &path, Gray8 &img, std::string &err)
{
    img = Gray8();
    GrayRows ctx{&img};
    if (!png_read_gray8_rows(path, gray_header, gray_row, &ctx, err)) { img = Gray8(); return false; }
    return true;
}

static bool png_read_gray8_whole(const std::string &path, Gray8 &img, std::string &err)   /* the old whole-buffer reader (selftest cross-check) */
{
    img = Gray8();
    std::string f;
    if (!read_file(path, f)) { err = "cannot read " + path; return false; }
    static const unsigned char sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    if (f.size() < 8 || std::memcmp(f.data(), sig, 8) != 0) { err = path + ": not a PNG"; return false; }
    const unsigned char *p = (const unsigned char *)f.data();
    size_t at = 8;
    uint32_t w = 0, h = 0;
    std::string idat;
    bool header = false;
    while (at + 12 <= f.size()) {
        uint32_t len = be32(p + at);
        if (at + 12 + (size_t)len > f.size()) { err = path + ": truncated chunk"; return false; }
        const char *type = (const char *)p + at + 4;
        const unsigned char *data = p + at + 8;
        if (!std::memcmp(type, "IHDR", 4)) {
            if (len < 13) { err = path + ": bad IHDR"; return false; }
            w = be32(data);
            h = be32(data + 4);
            if (data[8] != 8 || data[9] != 0 || data[12] != 0) { err = path + ": only 8-bit gray, non-interlaced PNGs"; return false; }
            header = true;
        } else if (!std::memcmp(type, "IDAT", 4)) {
            idat.append((const char *)data, len);
        } else if (!std::memcmp(type, "IEND", 4)) {
            break;
        }
        at += 12 + (size_t)len;
    }
    if (!header || !w || !h) { err = path + ": no image header"; return false; }
    size_t stride = (size_t)w + 1, raw_size = stride * h;
    std::vector<uint8_t> raw(raw_size);
    z_stream z;
    std::memset(&z, 0, sizeof z);
    if (inflateInit(&z) != Z_OK) { err = "inflateInit"; return false; }
    z.next_in = (Bytef *)idat.data();
    size_t in_left = idat.size(), out_done = 0;
    int rc = Z_OK;
    while (rc == Z_OK) {
        z.avail_in = (uInt)std::min<size_t>(in_left, 1u << 30);
        z.next_out = raw.data() + out_done;
        z.avail_out = (uInt)std::min<size_t>(raw_size - out_done, 1u << 30);
        uInt in0 = z.avail_in, out0 = z.avail_out;
        rc = inflate(&z, Z_NO_FLUSH);
        in_left -= in0 - z.avail_in;
        out_done += out0 - z.avail_out;
        if (out_done == raw_size) break;
        if (rc == Z_OK && in0 == z.avail_in && out0 == z.avail_out) break;
    }
    inflateEnd(&z);
    if (out_done != raw_size) { err = path + ": short image data"; return false; }
    img.w = (int)w;
    img.h = (int)h;
    img.px.assign((size_t)w * h, 0);
    const uint8_t *zero = nullptr;
    std::vector<uint8_t> zeros(w, 0);
    zero = zeros.data();
    for (uint32_t y = 0; y < h; y++) {
        uint8_t ft = raw[y * stride];
        const uint8_t *src = &raw[y * stride + 1];
        uint8_t *dst = &img.px[(size_t)y * w];
        const uint8_t *up = y ? &img.px[(size_t)(y - 1) * w] : zero;
        switch (ft) {
        case 0: std::memcpy(dst, src, w); break;
        case 1: dst[0] = src[0]; for (uint32_t x = 1; x < w; x++) dst[x] = (uint8_t)(src[x] + dst[x - 1]); break;
        case 2: for (uint32_t x = 0; x < w; x++) dst[x] = (uint8_t)(src[x] + up[x]); break;
        case 3:
            dst[0] = (uint8_t)(src[0] + up[0] / 2);
            for (uint32_t x = 1; x < w; x++) dst[x] = (uint8_t)(src[x] + (dst[x - 1] + up[x]) / 2);
            break;
        case 4:
            dst[0] = (uint8_t)(src[0] + paeth(0, up[0], 0));
            for (uint32_t x = 1; x < w; x++) dst[x] = (uint8_t)(src[x] + paeth(dst[x - 1], up[x], up[x - 1]));
            break;
        default: err = path + ": bad filter type"; img = Gray8(); return false;
        }
    }
    return true;
}

/* rows filtered by `filters(y)` (0..4; the writer uses 0, the selftest all five) and deflated into one IDAT */
static bool png_encode_rows(const uint8_t *px, int w, int h, int level, std::string &out, int (*filters)(int))
{
    out.clear();
    static const char sig[8] = {(char)137, 80, 78, 71, 13, 10, 26, 10};
    out.append(sig, 8);
    std::string ihdr;
    put32(ihdr, (uint32_t)w);
    put32(ihdr, (uint32_t)h);
    ihdr += (char)8; ihdr += (char)0; ihdr += (char)0; ihdr += (char)0; ihdr += (char)0;
    chunk(out, "IHDR", ihdr);
    z_stream z;
    std::memset(&z, 0, sizeof z);
    if (deflateInit(&z, level) != Z_OK) return false;
    std::string comp;
    std::vector<uint8_t> row((size_t)w + 1);
    std::vector<uint8_t> buf(1u << 20);
    for (int y = 0; y < h; y++) {
        const uint8_t *cur = px + (size_t)y * w, *up = y ? px + (size_t)(y - 1) * w : nullptr;
        int ft = filters ? filters(y) : 0;
        row[0] = (uint8_t)ft;
        for (int x = 0; x < w; x++) {
            int a = x ? cur[x - 1] : 0, b = up ? up[x] : 0, c = x && up ? up[x - 1] : 0;
            int pred = ft == 1 ? a : ft == 2 ? b : ft == 3 ? (a + b) / 2 : ft == 4 ? paeth(a, b, c) : 0;
            row[(size_t)x + 1] = (uint8_t)(cur[x] - pred);
        }
        z.next_in = row.data();
        z.avail_in = (uInt)row.size();
        int flush = y + 1 == h ? Z_FINISH : Z_NO_FLUSH;
        do {
            z.next_out = buf.data();
            z.avail_out = (uInt)buf.size();
            if (deflate(&z, flush) == Z_STREAM_ERROR) { deflateEnd(&z); return false; }
            comp.append((const char *)buf.data(), buf.size() - z.avail_out);
        } while (z.avail_out == 0);                       /* a full buffer: more output pending */
    }
    deflateEnd(&z);
    for (size_t at = 0; at < comp.size(); at += (size_t)1 << 30)
        chunk(out, "IDAT", comp.substr(at, std::min<size_t>(comp.size() - at, (size_t)1 << 30)));
    chunk(out, "IEND", std::string());
    return true;
}

bool png_encode_gray8(const uint8_t *px, int w, int h, int level, std::string &out)
{
    return w > 0 && h > 0 && png_encode_rows(px, w, h, level, out, nullptr);
}

static bool png_encode_ct_rows(int w, int h, int channels, int level, void (*fill)(void *ctx, int y, uint8_t *row), void *ctx, std::string &out);

bool png_encode_gray8_rows(int w, int h, int level, void (*fill)(void *ctx, int y, uint8_t *row), void *ctx, std::string &out)
{
    return png_encode_ct_rows(w, h, 1, level, fill, ctx, out);
}

struct RgbRows { const uint8_t *rgb; int w; };

static void rgb_row(void *ctx, int y, uint8_t *row)
{
    const RgbRows *r = (const RgbRows *)ctx;
    std::memcpy(row, r->rgb + (size_t)y * r->w * 3, (size_t)r->w * 3);
}

bool png_write_rgb(const std::string &path, const uint8_t *rgb, int w, int h, std::string &err)
{
    RgbRows r{rgb, w};
    std::string data;
    if (!png_encode_ct_rows(w, h, 3, 6, rgb_row, &r, data)) { err = "PNG encode failed"; return false; }
    if (!write_atomic(path, data)) { err = "cannot write " + path; return false; }
    return true;
}

/* gray (1 channel, colour type 0) or RGB (3, colour type 2), 8 bits, filter none */
static bool png_encode_ct_rows(int w, int h, int channels, int level, void (*fill)(void *ctx, int y, uint8_t *row), void *ctx, std::string &out)
{
    out.clear();
    if (w <= 0 || h <= 0) return false;
    static const char sig[8] = {(char)137, 80, 78, 71, 13, 10, 26, 10};
    out.append(sig, 8);
    std::string ihdr;
    put32(ihdr, (uint32_t)w);
    put32(ihdr, (uint32_t)h);
    ihdr += (char)8; ihdr += (char)(channels == 3 ? 2 : 0); ihdr += (char)0; ihdr += (char)0; ihdr += (char)0;
    chunk(out, "IHDR", ihdr);
    z_stream z;
    std::memset(&z, 0, sizeof z);
    if (deflateInit(&z, level) != Z_OK) return false;
    std::string comp;
    std::vector<uint8_t> row((size_t)w * channels + 1, 0), buf(1u << 20);
    for (int y = 0; y < h; y++) {
        row[0] = 0;                                       /* filter: none */
        fill(ctx, y, row.data() + 1);
        z.next_in = row.data();
        z.avail_in = (uInt)row.size();
        int flush = y + 1 == h ? Z_FINISH : Z_NO_FLUSH;
        do {
            z.next_out = buf.data();
            z.avail_out = (uInt)buf.size();
            if (deflate(&z, flush) == Z_STREAM_ERROR) { deflateEnd(&z); return false; }
            comp.append((const char *)buf.data(), buf.size() - z.avail_out);
        } while (z.avail_out == 0);
    }
    deflateEnd(&z);
    for (size_t at = 0; at < comp.size(); at += (size_t)1 << 30)
        chunk(out, "IDAT", comp.substr(at, std::min<size_t>(comp.size() - at, (size_t)1 << 30)));
    chunk(out, "IEND", std::string());
    return true;
}

bool png_write_gray8(const std::string &path, const uint8_t *px, int w, int h, std::string &err)
{
    std::string data;
    if (!png_encode_gray8(px, w, h, 1, data)) { err = "PNG encode failed"; return false; }
    if (!write_atomic(path, data)) { err = "cannot write " + path; return false; }
    return true;
}

/* ---- NPY ----------------------------------------------------------------------- */

Npy::~Npy() { close(); }

/* the platform's file: a HANDLE on Windows, an int descriptor (allocated) elsewhere */
#ifdef _WIN32
typedef HANDLE NpyFile;
static bool npy_open(const std::string &path, NpyFile &h)
{
    h = CreateFileW(widen(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                    OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    return h != INVALID_HANDLE_VALUE;
}
static void npy_close(NpyFile h) { CloseHandle(h); }
static void *npy_handle(NpyFile h) { return h; }
/* bytes at an offset (OVERLAPPED: no shared file pointer, safe from several threads) */
static bool npy_read_at(void *file, uint64_t at, void *dst, size_t n, size_t &got_out)
{
    OVERLAPPED ov{};
    ov.Offset = (DWORD)at;
    ov.OffsetHigh = (DWORD)(at >> 32);
    DWORD got = 0;
    bool ok = ReadFile((HANDLE)file, dst, (DWORD)n, &got, &ov) != 0;
    got_out = got;
    return ok;
}
#else
typedef int NpyFile;
static bool npy_open(const std::string &path, NpyFile &h)
{
    h = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    return h >= 0;
}
static void npy_close(NpyFile h) { ::close(h); }
static void *npy_handle(NpyFile h) { return new int(h); }
static bool npy_read_at(void *file, uint64_t at, void *dst, size_t n, size_t &got_out)
{
    ssize_t got = 0;
    do got = pread(*(int *)file, dst, n, (off_t)at); while (got < 0 && errno == EINTR);
    got_out = got > 0 ? (size_t)got : 0;
    return got >= 0;
}
#endif

void Npy::close()
{
#ifdef _WIN32
    if (file_) CloseHandle((HANDLE)file_);
#else
    if (file_) { ::close(*(int *)file_); delete (int *)file_; }
#endif
    file_ = nullptr;
    shape_.clear();
}

bool Npy::open(const std::string &path, std::string &err)
{
    close();
    NpyFile h;
    if (!npy_open(path, h)) { err = "cannot open " + path; return false; }
    unsigned char head[12];
    size_t got = 0;
    void *probe = npy_handle(h);
    bool head_ok = npy_read_at(probe, 0, head, sizeof head, got) && got >= 10 && std::memcmp(head, "\x93NUMPY", 6) == 0;
    auto fail = [&](const std::string &why) {
#ifndef _WIN32
        delete (int *)probe;
#endif
        npy_close(h);
        err = why;
        return false;
    };
    if (!head_ok) return fail(path + ": not a .npy file");
    uint32_t hlen = head[6] == 1 ? (uint32_t)(head[8] | (head[9] << 8)) : (uint32_t)(head[8] | (head[9] << 8) | (head[10] << 16) | (head[11] << 24));
    uint32_t pre = head[6] == 1 ? 10 : 12;
    std::string hdr(hlen, '\0');
    if (!npy_read_at(probe, pre, &hdr[0], hlen, got) || got != hlen) return fail(path + ": short header");
    if (hdr.find("'|u1'") == std::string::npos && hdr.find("'<u1'") == std::string::npos && hdr.find("'u1'") == std::string::npos)
        return fail(path + ": not uint8");
    if (hdr.find("'fortran_order': False") == std::string::npos) return fail(path + ": not C order");
    size_t sp = hdr.find("'shape'"), lp = sp == std::string::npos ? sp : hdr.find('(', sp), rp = lp == std::string::npos ? lp : hdr.find(')', lp);
    if (rp == std::string::npos) return fail(path + ": no shape");
    std::string dims = hdr.substr(lp + 1, rp - lp - 1);
    for (size_t at = 0; at < dims.size();) {
        while (at < dims.size() && (dims[at] == ' ' || dims[at] == ',')) at++;
        if (at >= dims.size()) break;
        shape_.push_back((size_t)std::strtoull(dims.c_str() + at, nullptr, 10));
        while (at < dims.size() && dims[at] != ',') at++;
    }
    file_ = probe;
    data_offset_ = pre + hlen;
    return true;
}

bool Npy::read(uint64_t offset, size_t n, uint8_t *dst) const
{
    if (!file_) return false;
    size_t done = 0;
    while (done < n) {
        size_t want = std::min<size_t>(n - done, 64u << 20), got = 0;
        if (!npy_read_at(file_, data_offset_ + offset + done, dst + done, want, got) || got == 0) return false;
        done += got;
    }
    return true;
}

/* ---- selftest ------------------------------------------------------------------ */

static int filter_cycle(int y) { return y % 5; }

int io_selftest(const std::string &dir)
{
    int fails = 0;
    make_dirs(dir);
    {
        FileLease a, b, writer;
        std::string lock = join_path(dir, "io_lease.lock");
        fails += !a.open(lock) || !b.open(lock) || writer.open(lock, true);
        a.close();
        fails += writer.open(lock, true);
        b.close();
        fails += !writer.open(lock, true) || a.open(lock);
        writer.close();
        fails += !a.open(lock);
    }
    std::string p = join_path(dir, "io_test.txt"), back;
    fails += !write_atomic(p, "one\r\n") || !append_file(p, "two\r\n") || !read_file(p, back) || back != "one\r\ntwo\r\n";
    uint64_t mt = 0, sz = 0;
    fails += !file_stamp(p, mt, sz) || sz != 10;
    fails += !move_file(p, join_path(dir, "io_test_moved.txt")) || file_exists(p) || !file_exists(join_path(dir, "io_test_moved.txt"));
    {                                                     /* read_exact: the size, a missing file, a wrong size */
        char buf[16] = {0};
        std::string q = join_path(dir, "io_exact.bin");
        fails += !write_atomic(q, "0123456789") || read_exact(q, buf, 10) != 0 || std::memcmp(buf, "0123456789", 10) != 0;
        fails += read_exact(q, buf, 9) != -1 || read_exact(q, buf, 11) != -1;
        fails += read_exact(join_path(dir, "io_exact_missing.bin"), buf, 10) != 1;
        fails += read_exact(join_path(join_path(dir, "no_such_dir"), "io_exact.bin"), buf, 10) != 1;
        remove_file(q);
    }
    auto names = list_dir(dir, "io_test*.txt");
    fails += names.size() != 1 || names[0] != "io_test_moved.txt";
    std::string iso = utc_iso();
    fails += iso.size() != 32 || iso[10] != 'T' || iso.compare(26, 6, "+00:00") != 0;
    fails += file_stem("a\\b\\c_d.tif") != "c_d";
    /* PNG: the writer's filter 0 and every filter type through the reader */
    Gray8 g;
    g.w = 77; g.h = 41;
    g.px.resize((size_t)g.w * g.h);
    for (size_t i = 0; i < g.px.size(); i++) g.px[i] = (uint8_t)((i * 2654435761u) >> 13);
    std::string enc;
    Gray8 dec;
    std::string err;
    fails += !png_write_gray8(join_path(dir, "io_test.png"), g.px.data(), g.w, g.h, err) ||
             !png_read_gray8(join_path(dir, "io_test.png"), dec, err) || dec.w != g.w || dec.h != g.h || dec.px != g.px;
    {   /* a rect (2026-11-05): inside, and across the image's corner (0 off the image) */
        Gray8 pr;
        bool pok = png_read_gray8_rect(join_path(dir, "io_test.png"), 5, 3, 70, 40, pr, err) && pr.w == 65 && pr.h == 37;
        for (int y = 0; pok && y < pr.h; y++) pok = std::memcmp(&pr.px[(size_t)y * 65], &g.px[(size_t)(3 + y) * g.w + 5], 65) == 0;
        pok = pok && png_read_gray8_rect(join_path(dir, "io_test.png"), -2, 39, 3, 43, pr, err) && pr.w == 5 && pr.h == 4 && pr.px[0] == 0 &&
              pr.px[2] == g.px[(size_t)39 * g.w] && pr.px[(size_t)2 * 5 + 2] == 0;
        if (!pok) { std::fprintf(stderr, "  ann_io: png rect\n"); fails++; }
    }
    fails += !png_encode_rows(g.px.data(), g.w, g.h, 6, enc, filter_cycle) || !write_atomic(join_path(dir, "io_test_f.png"), enc) ||
             !png_read_gray8(join_path(dir, "io_test_f.png"), dec, err) || dec.px != g.px;
    /* the row reader against the whole-buffer reader, with the image data cut into 13-byte IDAT chunks (row
     * boundaries fall inside chunks, and chunks inside rows) */
    {
        std::string split(enc.data(), 8), idat;
        size_t at = 8;
        while (at + 12 <= enc.size()) {
            uint32_t len = be32((const unsigned char *)enc.data() + at);
            std::string type = enc.substr(at + 4, 4), data = enc.substr(at + 8, len);
            if (type == "IDAT") idat += data;
            else {
                if (type == "IEND")
                    for (size_t k = 0; k < idat.size(); k += 13) chunk(split, "IDAT", idat.substr(k, 13));
                chunk(split, type.c_str(), data);
            }
            at += 12 + (size_t)len;
        }
        Gray8 whole;
        fails += !write_atomic(join_path(dir, "io_test_split.png"), split) || !png_read_gray8(join_path(dir, "io_test_split.png"), dec, err) ||
                 dec.px != g.px || !png_read_gray8_whole(join_path(dir, "io_test_split.png"), whole, err) || whole.px != g.px;
        std::string bad = split.substr(0, split.size() / 2);   /* truncated: refused, no crash */
        fails += !write_atomic(join_path(dir, "io_test_bad.png"), bad) || png_read_gray8(join_path(dir, "io_test_bad.png"), dec, err);
    }
    /* the task queue: in order, idle when drained, inline once stopped */
    {
        TaskQueue q;
        std::vector<int> seen;
        std::mutex smu;
        q.post([&] { std::lock_guard<std::mutex> lk(smu); seen.push_back(0); });   /* before start: runs here */
        q.start();
        for (int i = 1; i <= 50; i++) q.post([&, i] { if (i == 7) sleep_ms(20); std::lock_guard<std::mutex> lk(smu); seen.push_back(i); });
        q.wait_idle();
        bool ordered = seen.size() == 51;
        for (size_t i = 0; ordered && i < seen.size(); i++) ordered = seen[i] == (int)i;
        fails += !ordered || q.backlog() != 0 || !q.alive();
        q.stop();
        bool ran_here = false;
        q.post([&] { ran_here = true; });
        fails += !ran_here || q.alive();
    }
    /* TIFF: many strips through several threads */
    Gray8 t;
    t.w = 1031; t.h = 517;
    t.px.resize((size_t)t.w * t.h);
    for (size_t i = 0; i < t.px.size(); i++) t.px[i] = (uint8_t)(i % 251);
    Gray8 tr;
    fails += !tiff_write_gray8(join_path(dir, "io_test.tif"), t, err) || !tiff_read_gray8(join_path(dir, "io_test.tif"), tr, err, 6) ||
             tr.w != t.w || tr.h != t.h || tr.px != t.px;
    {   /* a rect (2026-11-05): inside the page, and across its corner (0 off the page) */
        Gray8 rr;
        bool rok = tiff_read_gray8_rect(join_path(dir, "io_test.tif"), 37, 21, 1001, 390, rr, err, 3) && rr.w == 964 && rr.h == 369;
        for (int y = 0; rok && y < rr.h; y++)
            rok = std::memcmp(&rr.px[(size_t)y * rr.w], &t.px[(size_t)(21 + y) * t.w + 37], (size_t)rr.w) == 0;
        rok = rok && tiff_read_gray8_rect(join_path(dir, "io_test.tif"), 1000, 500, 1040, 530, rr, err) && rr.w == 40 && rr.h == 30 &&
              rr.px[0] == t.px[(size_t)500 * t.w + 1000] && rr.px[31] == 0 && rr.px[(size_t)17 * 40] == 0 &&
              rr.px[(size_t)16 * 40 + 30] == t.px[(size_t)516 * t.w + 1030];
        if (!rok) { std::fprintf(stderr, "  ann_io: tiff rect\n"); fails++; }
    }
    /* NPY: a [3, 5, 7] uint8 array */
    std::string head = "{'descr': '|u1', 'fortran_order': False, 'shape': (3, 5, 7), }";
    while ((10 + head.size() + 1) % 64) head += ' ';
    head += '\n';
    std::string npy = std::string("\x93NUMPY\x01\x00", 8);
    npy += (char)(head.size() & 0xFF);
    npy += (char)(head.size() >> 8);
    npy += head;
    for (int i = 0; i < 105; i++) npy += (char)i;
    write_atomic(join_path(dir, "io_test.npy"), npy);
    Npy a;
    uint8_t row[7];
    fails += !a.open(join_path(dir, "io_test.npy"), err) || a.shape() != std::vector<size_t>{3, 5, 7} || !a.read(2 * 35 + 3 * 7, 7, row) ||
             row[0] != 91 || row[6] != 97;
    std::fprintf(stderr, "  ann_io selftest: %s%s\n", fails ? "FAIL " : "ok", fails ? err.c_str() : "");
    return fails;
}

}  // namespace ann
