#ifndef IA_APP_H
#define IA_APP_H

/* ia_app -- inkaudit.exe, the ink audit (docs/inkaudit.md): one fine-tune run's map over the CT of an annotator line,
 * the user's false positive / false negative marks on it, an "explain" job per batch of marks (scripts/ink/inkinf.py
 * on the RTX PRO 4000 through the orchestrator), and the ranked list of training strokes that pushed each mark toward
 * the mistake or against it -- a click jumps to the stroke and outlines it.
 *
 * User 2026-10-08: "let me label bad points in a separate C++ tool on the generated output from ink labeling, then
 * have it give me a list of strokes that contributed to the false positive/negative classification please."
 *
 * Built on the annotator's modules (ann_gpu canvas, ann_workspace, ann_io, ann_labels runs); its rules hold here: no
 * file IO on the UI thread, agents test it off-screen only (INKAUDIT_TEST_OFFSCREEN=1 + INKAUDIT_TEST_WORKSPACE /
 * INKAUDIT_TEST_AUDIT_DIR / INKAUDIT_TEST_SCRIPT, INKAUDIT_TEST_NO_SUBMIT=1). */

#include <string>

namespace ia {

int inkaudit_main(void *hinstance, int show);
int inkaudit_selftest(const std::string &scratch_dir);

}  // namespace ia

#endif
