#ifndef SHEET_DEPTH_RESTORE_H
#define SHEET_DEPTH_RESTORE_H

/* Recover supported cells excluded only by an export's minority depth sign.
 * Copies the exact corner grid and permutes depth samples; never fills holes
 * or changes world geometry. Config names ledger, canvas, out_dir, id, rect.
 * The first version accepts unreflected sheet windows only. */
int SheetDepthRestore_run(const char *config_path);
/* 2026-11-04: a served sheet volume converted with depth_normalization (10-19..11-04) gets its restored cells (support
 * and not inward, per block) back in their render order, chunk file by chunk file through a journal (exact, restartable,
 * never twice). Job: sheet-render-order-repair-job-v1 (see the .c). 0 = ok. */
int SheetDepthRestore_render_order_repair(const char *job_path);
int SheetDepthRestore_selftest(void);

#endif
