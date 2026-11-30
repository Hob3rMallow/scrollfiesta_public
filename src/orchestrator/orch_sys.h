#ifndef ORCH_SYS_H
#define ORCH_SYS_H

/* orch_sys -- the operating system under the orchestrator: files, paths, time, the process itself.
 *
 * The toolchain port (2026-10-13; docs/toolchain-port.md): one orchestrator for Windows and Linux. What the engine
 * did with Win32 calls inline goes through these, and the Windows implementations ARE those calls, so the local machine's
 * engine behaves as before (paths keep their backslashes there). Job supervision is orch_proc's (orch_proc.cpp on
 * Windows, orch_proc_posix.cpp elsewhere). */

#include <cstdint>
#include <cstdio>
#include <ctime>
#include <string>
#include <vector>

namespace orch {

/* the path separator of this OS, as a literal to concatenate ("dir" ORCH_SEP "x.json") and as a char */
#ifdef _WIN32
#define ORCH_SEP "\\"
#else
#define ORCH_SEP "/"
#endif
extern const char kPathSep;

/* a path joined with a separator unless one is there already */
std::string path_join(const std::string &dir, const std::string &name);

/* files: UTF-8 paths */
FILE *sys_fopen(const std::string &path, const char *mode);
int sys_fseek64(FILE *f, int64_t offset, int whence);
bool sys_exists(const std::string &path);
bool sys_is_dir(const std::string &path);
uint64_t sys_file_size(const std::string &path);          /* 0 when absent */
bool sys_make_dir(const std::string &path);               /* one level; true when it exists afterwards */
bool sys_make_dirs(const std::string &path);              /* every level */
bool sys_remove_file(const std::string &path);
bool sys_remove_dir(const std::string &path);              /* an empty directory */
bool sys_touch(const std::string &path, std::string &err); /* created if absent, never truncated */
/* rename, durable (written through); replace: over an existing target; cross_volume: copy when the volumes differ */
bool sys_rename(const std::string &from, const std::string &to, bool replace, bool cross_volume, std::string &err);
/* the names (not paths) of the regular files in dir matching a pattern with '*' wildcards ("*.json") */
std::vector<std::string> sys_list_files(const std::string &dir, const std::string &pattern);

/* an exclusive lock on a file: 0 and an open handle; -1 with err (held_elsewhere when another process holds it). The
 * handle is never inherited by a child. what_written: text written into the file (who holds it) */
int sys_lock_file(const std::string &path, const std::string &what_written, void *&handle, bool &held_elsewhere,
                  std::string &err);

/* the process */
uint32_t sys_pid();
uint64_t sys_ticks();                                      /* a high-resolution counter (unique keys) */
std::string sys_self_exe();
std::string sys_temp_dir();                                /* with a trailing separator */
void sys_sleep(double seconds);
[[noreturn]] void sys_exit_now(int code);                  /* no destructors, no atexit (the handover's exit) */

/* time */
double sys_timegm(struct tm *t);                            /* UTC broken-down time -> seconds since the epoch */
bool sys_gmtime(time_t t, struct tm *out);

int sys_selftest();

}  // namespace orch

#endif
