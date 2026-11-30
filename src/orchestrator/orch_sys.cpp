#include "orch_sys.h"

#include <chrono>
#include <cstring>
#include <thread>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dirent.h>
#include <fcntl.h>
#include <fnmatch.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <cerrno>
#include <climits>
#include <cstdlib>
#endif

namespace orch {

#ifdef _WIN32
const char kPathSep = '\\';
#else
const char kPathSep = '/';
#endif

std::string path_join(const std::string &dir, const std::string &name)
{
    if (dir.empty()) return name;
    char last = dir.back();
    if (last == '\\' || last == '/') return dir + name;
    return dir + kPathSep + name;
}

void sys_sleep(double seconds)
{
    if (seconds <= 0) return;
#ifdef _WIN32
    Sleep((DWORD)(seconds * 1000));
#else
    std::this_thread::sleep_for(std::chrono::microseconds((long long)(seconds * 1e6)));
#endif
}

#ifdef _WIN32
/* ================================================================== Windows: the calls the engine always made */

/* UTF-8 <-> UTF-16, file-private: the GUIs link this file without orch_proc's copies */
static std::wstring widen(const std::string &s)
{
    if (s.empty()) return std::wstring();
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w((size_t)n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), &w[0], n);
    return w;
}

static std::string narrow(const std::wstring &w)
{
    if (w.empty()) return std::string();
    int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string s((size_t)n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), &s[0], n, nullptr, nullptr);
    return s;
}

FILE *sys_fopen(const std::string &path, const char *mode)
{
    return _wfopen(widen(path).c_str(), widen(mode).c_str());
}

int sys_fseek64(FILE *f, int64_t offset, int whence)
{
    return _fseeki64(f, offset, whence);
}

bool sys_exists(const std::string &path)
{
    return GetFileAttributesW(widen(path).c_str()) != INVALID_FILE_ATTRIBUTES;
}

bool sys_is_dir(const std::string &path)
{
    DWORD a = GetFileAttributesW(widen(path).c_str());
    return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY);
}

uint64_t sys_file_size(const std::string &path)
{
    WIN32_FILE_ATTRIBUTE_DATA a;
    if (!GetFileAttributesExW(widen(path).c_str(), GetFileExInfoStandard, &a)) return 0;
    return ((uint64_t)a.nFileSizeHigh << 32) | a.nFileSizeLow;
}

bool sys_make_dir(const std::string &path)
{
    CreateDirectoryW(widen(path).c_str(), nullptr);
    return sys_is_dir(path);
}

bool sys_make_dirs(const std::string &path)
{
    std::wstring w = widen(path);
    for (size_t i = 3; i <= w.size(); i++)
        if (i == w.size() || w[i] == L'\\' || w[i] == L'/') CreateDirectoryW(w.substr(0, i).c_str(), nullptr);
    return sys_is_dir(path);
}

bool sys_remove_file(const std::string &path)
{
    return DeleteFileW(widen(path).c_str()) != 0;
}

bool sys_remove_dir(const std::string &path)
{
    return RemoveDirectoryW(widen(path).c_str()) != 0;
}

bool sys_touch(const std::string &path, std::string &err)
{
    HANDLE h = CreateFileW(widen(path).c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                           OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) { err = "cannot create " + path + " (error " + std::to_string(GetLastError()) + ")"; return false; }
    CloseHandle(h);
    return true;
}

bool sys_rename(const std::string &from, const std::string &to, bool replace, bool cross_volume, std::string &err)
{
    DWORD flags = MOVEFILE_WRITE_THROUGH | (replace ? MOVEFILE_REPLACE_EXISTING : 0) | (cross_volume ? MOVEFILE_COPY_ALLOWED : 0);
    if (MoveFileExW(widen(from).c_str(), widen(to).c_str(), flags)) return true;
    err = "error " + std::to_string(GetLastError());
    return false;
}

std::vector<std::string> sys_list_files(const std::string &dir, const std::string &pattern)
{
    std::vector<std::string> out;
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW((widen(dir) + L"\\" + widen(pattern)).c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) return out;
    do { if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) out.push_back(narrow(fd.cFileName)); } while (FindNextFileW(h, &fd));
    FindClose(h);
    return out;
}

int sys_lock_file(const std::string &path, const std::string &what_written, void *&handle, bool &held_elsewhere,
                  std::string &err)
{
    handle = nullptr;
    held_elsewhere = false;
    /* write access shared with no one: a second process cannot open it; readers can */
    HANDLE h = CreateFileW(widen(path).c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        DWORD e = GetLastError();
        held_elsewhere = e == ERROR_SHARING_VIOLATION;
        err = "error " + std::to_string(e);
        return -1;
    }
    DWORD wrote = 0;
    WriteFile(h, what_written.data(), (DWORD)what_written.size(), &wrote, nullptr);
    SetEndOfFile(h);
    handle = h;
    return 0;
}

uint32_t sys_pid()
{
    return GetCurrentProcessId();
}

uint64_t sys_ticks()
{
    LARGE_INTEGER q;
    QueryPerformanceCounter(&q);
    return (uint64_t)q.QuadPart;
}

std::string sys_self_exe()
{
    wchar_t buf[MAX_PATH * 4];
    DWORD n = GetModuleFileNameW(nullptr, buf, (DWORD)(sizeof buf / sizeof buf[0]));
    return narrow(std::wstring(buf, n));
}

std::string sys_temp_dir()
{
    wchar_t tmp[MAX_PATH];
    GetTempPathW(MAX_PATH, tmp);
    return narrow(tmp);
}

void sys_exit_now(int code)
{
    ExitProcess((UINT)code);
}

double sys_timegm(struct tm *t)
{
    return (double)_mkgmtime(t);
}

bool sys_gmtime(time_t t, struct tm *out)
{
    return gmtime_s(out, &t) == 0;
}

#else
/* ================================================================== POSIX */

FILE *sys_fopen(const std::string &path, const char *mode)
{
    return std::fopen(path.c_str(), mode);
}

int sys_fseek64(FILE *f, int64_t offset, int whence)
{
    return fseeko(f, (off_t)offset, whence);
}

bool sys_exists(const std::string &path)
{
    struct stat st;
    return stat(path.c_str(), &st) == 0;
}

bool sys_is_dir(const std::string &path)
{
    struct stat st;
    return stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

uint64_t sys_file_size(const std::string &path)
{
    struct stat st;
    return stat(path.c_str(), &st) == 0 ? (uint64_t)st.st_size : 0;
}

bool sys_make_dir(const std::string &path)
{
    mkdir(path.c_str(), 0777);
    return sys_is_dir(path);
}

bool sys_make_dirs(const std::string &path)
{
    for (size_t i = 1; i <= path.size(); i++)
        if (i == path.size() || path[i] == '/') mkdir(path.substr(0, i).c_str(), 0777);
    return sys_is_dir(path);
}

bool sys_remove_file(const std::string &path)
{
    return unlink(path.c_str()) == 0;
}

bool sys_remove_dir(const std::string &path)
{
    return rmdir(path.c_str()) == 0;
}

bool sys_touch(const std::string &path, std::string &err)
{
    int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_CLOEXEC, 0644);
    if (fd < 0) { err = "cannot create " + path + " (" + std::strerror(errno) + ")"; return false; }
    close(fd);
    return true;
}

static void fsync_dir_of(const std::string &path)
{
    size_t s = path.find_last_of('/');
    std::string dir = s == std::string::npos ? std::string(".") : s == 0 ? std::string("/") : path.substr(0, s);
    int fd = open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd >= 0) { fsync(fd); close(fd); }
}

static bool copy_file(const std::string &from, const std::string &to, std::string &err)
{
    int in = open(from.c_str(), O_RDONLY | O_CLOEXEC);
    if (in < 0) { err = std::strerror(errno); return false; }
    std::string tmp = to + ".copying";
    int out = open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (out < 0) { err = std::strerror(errno); close(in); return false; }
    char buf[1 << 16];
    bool ok = true;
    for (;;) {
        ssize_t n = read(in, buf, sizeof buf);
        if (n == 0) break;
        if (n < 0) { if (errno == EINTR) continue; ok = false; break; }
        for (ssize_t done = 0; done < n;) {
            ssize_t w = write(out, buf + done, (size_t)(n - done));
            if (w < 0) { if (errno == EINTR) continue; ok = false; break; }
            done += w;
        }
        if (!ok) break;
    }
    if (ok) ok = fsync(out) == 0;
    if (!ok) err = std::strerror(errno);
    close(in);
    close(out);
    if (ok && rename(tmp.c_str(), to.c_str()) != 0) { err = std::strerror(errno); ok = false; }
    if (!ok) unlink(tmp.c_str());
    return ok;
}

bool sys_rename(const std::string &from, const std::string &to, bool replace, bool cross_volume, std::string &err)
{
    if (!replace) {
        /* no replace: link the target in (fails when it exists), then drop the source */
        if (link(from.c_str(), to.c_str()) == 0) {
            unlink(from.c_str());
            fsync_dir_of(to);
            return true;
        }
        if (errno != EXDEV || !cross_volume) { err = std::strerror(errno); return false; }
        if (sys_exists(to)) { err = "the target exists"; return false; }
    } else if (rename(from.c_str(), to.c_str()) == 0) {
        fsync_dir_of(to);
        return true;
    } else if (errno != EXDEV || !cross_volume) {
        err = std::strerror(errno);
        return false;
    }
    if (!copy_file(from, to, err)) return false;               /* across volumes: a copy, then the source goes */
    unlink(from.c_str());
    fsync_dir_of(to);
    return true;
}

std::vector<std::string> sys_list_files(const std::string &dir, const std::string &pattern)
{
    std::vector<std::string> out;
    DIR *d = opendir(dir.c_str());
    if (!d) return out;
    while (struct dirent *e = readdir(d)) {
        std::string name = e->d_name;
        if (name == "." || name == "..") continue;
        if (fnmatch(pattern.c_str(), name.c_str(), 0) != 0) continue;
        bool regular = e->d_type == DT_REG;
        if (e->d_type == DT_UNKNOWN || e->d_type == DT_LNK) {
            struct stat st;
            regular = stat((dir + "/" + name).c_str(), &st) == 0 && S_ISREG(st.st_mode);
        }
        if (regular) out.push_back(name);
    }
    closedir(d);
    return out;
}

int sys_lock_file(const std::string &path, const std::string &what_written, void *&handle, bool &held_elsewhere,
                  std::string &err)
{
    handle = nullptr;
    held_elsewhere = false;
    int fd = open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (fd < 0) { err = std::strerror(errno); return -1; }
    if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
        held_elsewhere = errno == EWOULDBLOCK;
        err = std::strerror(errno);
        close(fd);
        return -1;
    }
    if (ftruncate(fd, 0) == 0) {
        ssize_t w = write(fd, what_written.data(), what_written.size());
        (void)w;
    }
    handle = new int(fd);                                       /* held for the life of the process */
    return 0;
}

uint32_t sys_pid()
{
    return (uint32_t)getpid();
}

uint64_t sys_ticks()
{
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::string sys_self_exe()
{
    char buf[PATH_MAX];
    ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
    return n > 0 ? std::string(buf, (size_t)n) : std::string();
}

std::string sys_temp_dir()
{
    const char *t = std::getenv("TMPDIR");
    std::string d = t && *t ? t : "/tmp";
    return d.back() == '/' ? d : d + "/";
}

void sys_exit_now(int code)
{
    _exit(code);
}

double sys_timegm(struct tm *t)
{
    return (double)timegm(t);
}

bool sys_gmtime(time_t t, struct tm *out)
{
    return gmtime_r(&t, out) != nullptr;
}

#endif

/* ---- selftest -------------------------------------------------------------------- */

int sys_selftest()
{
    int fails = 0;
    std::string dir = sys_temp_dir() + "orch_sys_selftest_" + std::to_string(sys_pid());
    std::string deep = path_join(path_join(dir, "a"), "b");
    fails += !sys_make_dirs(deep) || !sys_is_dir(deep);
    fails += path_join("x", "y") != std::string("x") + kPathSep + "y" || path_join(std::string("x") + kPathSep, "y") != std::string("x") + kPathSep + "y";
    std::string f1 = path_join(deep, "one.json"), f2 = path_join(deep, "two.json"), f3 = path_join(dir, "three.json");
    if (FILE *f = sys_fopen(f1, "wb")) { std::fputs("12345", f); std::fclose(f); } else fails++;
    fails += !sys_exists(f1) || sys_file_size(f1) != 5 || sys_is_dir(f1);
    std::string err;
    fails += !sys_rename(f1, f2, false, false, err) || sys_exists(f1) || !sys_exists(f2);
    if (FILE *f = sys_fopen(f1, "wb")) { std::fputs("x", f); std::fclose(f); }
    fails += sys_rename(f1, f2, false, false, err);              /* no replace: refused, both stay */
    fails += !sys_exists(f1) || sys_file_size(f2) != 5;
    fails += !sys_rename(f1, f2, true, true, err) || sys_file_size(f2) != 1;
    fails += !sys_rename(f2, f3, true, true, err) || !sys_exists(f3);
    std::vector<std::string> names = sys_list_files(dir, "*.json");
    fails += names.size() != 1 || names[0] != "three.json";
    void *lock = nullptr;
    bool elsewhere = false;
    std::string lp = path_join(dir, "x.lock");
    fails += sys_lock_file(lp, "pid " + std::to_string(sys_pid()) + "\n", lock, elsewhere, err) != 0 || !lock;
    struct tm t = {};
    t.tm_year = 126; t.tm_mon = 9; t.tm_mday = 13; t.tm_hour = 12;
    double e = sys_timegm(&t);
    struct tm back = {};
    fails += e != 1791892800.0 || !sys_gmtime((time_t)e, &back) || back.tm_hour != 12 || back.tm_mday != 13;
    fails += sys_self_exe().empty() || sys_temp_dir().empty() || sys_ticks() == 0;
    sys_remove_file(f3);
    sys_remove_dir(deep);
    sys_remove_dir(path_join(dir, "a"));
    std::fprintf(stderr, "  orch_sys selftest: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

}  // namespace orch
