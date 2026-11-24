#ifndef SHEET_DEPTH_RESTORE_H
#define SHEET_DEPTH_RESTORE_H

/* Recover supported cells excluded only by an export's minority depth sign.
 * Copies the exact corner grid and permutes depth samples; never fills holes
 * or changes world geometry. Config names ledger, canvas, out_dir, id, rect.
 * The first version accepts unreflected sheet windows only. */
int SheetDepthRestore_run(const char *config_path);
int SheetDepthRestore_selftest(void);

#endif
