#ifndef ANN_PLATFORM_H
#define ANN_PLATFORM_H

/* ann_platform -- what the two GUI tools (annotator, inkaudit) ask of the operating system beyond files (ann_io.h):
 * where they keep their settings and logs, the venv's interpreter, a URL in the browser, page faults, other copies
 * of a tool, a crash hook, and paths written on another machine (the toolchain port, 2026-10-13;
 * docs/toolchain-port.md). On Windows each one is the call the tools made inline before. */

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace ann {

/* the folder an app keeps its settings, log and crash files in. Windows: %LOCALAPPDATA%\<app> (C:\<app> without the
 * variable). Elsewhere: $LOCALAPPDATA/<app> when the variable is set (the scripted tests point it at their scratch),
 * else ${XDG_STATE_HOME:-$HOME/.local/state}/<app>. Not created here. */
std::string app_data_dir(const std::string &app);
/* the repo's venv interpreter: python\.venv\Scripts\python.exe on Windows, python/.venv/bin/python elsewhere */
std::string venv_python(const std::string &root);
/* the URL in the default browser, without waiting (ShellExecute; xdg-open) */
void open_url(const std::string &url);
/* A separate annotator instance for an imported ZIP; the current workspace stays open. */
bool open_annotator_config(const std::string &config, std::string &error);
std::string choose_zip(const std::string &initial, bool save);
/* this process's page faults so far (the slow-frame log) */
uint64_t page_faults();
/* the panel's font: Segoe UI on Windows; DejaVu Sans (or Noto / Liberation Sans) where the system has it; "" =
 * Dear ImGui's own */
std::string ui_font_path();
/* how many OTHER processes run the executable `name` (without .exe: "inkaudit") */
int count_other_processes(const std::string &name);
/* POSIX: a fatal signal writes "CRASH: signal N" and a backtrace through `log` (which must write at once), then the
 * signal's default action runs. Windows keeps each app's own unhandled-exception filter (a minidump). */
void install_crash_log(void (*log)(const std::string &line));

/* PATHS WRITTEN ON ANOTHER MACHINE, by the rules of scripts/toolchain_env.py local_path. set_path_map takes the
 * machine file's path_map (prefix written elsewhere -> the same tree here) once; local_path returns p as a path here:
 *   relative -> under base (the repo root when base is empty);  absolute and present here -> p;
 *   a path_map prefix -> replaced (case-insensitively for a prefix written on Windows);
 *   inside another machine's checkout -> the tail under root that begins with one of root's top-level entries and
 *   exists here (D:\work\vesuvius-c\output\x on a Linux box);  otherwise p as written (the caller reports it). */
void set_path_map(const std::vector<std::pair<std::string, std::string>> &map);
/* the repo root local_path uses when it is given none (the apps set it at start, from find_repo_root) */
void set_path_root(const std::string &root);
std::string local_path(const std::string &p, const std::string &root, const std::string &base = std::string());

int platform_selftest(const std::string &scratch_dir);

}  // namespace ann

#endif
