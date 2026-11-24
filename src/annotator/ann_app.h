#ifndef ANN_APP_H
#define ANN_APP_H

/* ann_app -- the native annotator: a window with a region canvas (ann_gpu) and a control panel (Dear ImGui).
 *
 * User 2026-10-07: "This annotator is not making me happy. Make me one as a standalone windows application
 * (hardware-accelerated C/C++ please) with correct hooks to run things and ping some kind of an orchestrator for
 * workloads." Its pains: slow and laggy, sheets missing until restarts, running models.
 *
 * Same workspace and labels as the 8765 explorer (V page/depth, PageUp/PageDown or W/S depth, A/D band, F filter, O/B/M map, P paint,
 * 1/2/3 classes, E erase, Ctrl+Z / Ctrl+Y). Images go to the GPU once per view; a new sheet or map appears when
 * workspace.json or a map folder changes; retrains and base maps run as orchestrator jobs (127.0.0.1:8790), so
 * closing this window never stops one. */

#include <string>
#include <vector>

namespace ann {

int annotator_main(void *hinstance, int show);
int annotator_selftest(const std::string &scratch_dir);

}  // namespace ann

#endif
