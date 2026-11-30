/* asm_wrap_index -- the post-assembly WRAP INDEX stage (wrap_index.exe).
 *
 * Nodes are the assembly's final roots (pieces).  Inside a piece the azimuth about the axis curve is lifted over
 * the piece's chart graph, so each piece carries ONE integer gauge n_P and every chart c of it a lifted winding
 * W_c = Phi_c + n_P (turns; wrap = floor W).  Relations between pieces:
 *   radial      relate's layer hits (normal probes): chart b lies k wraps along chart a's normal (k = the crossing
 *               order; < 0.6 spacing = a duplicate surface, k = 0):  n_B - n_A = sense*k*dir - round(Phi_b - Phi_a)
 *   tangential  relate candidate seams (same material):              n_B - n_A = round(Phi_a - Phi_b)
 * The integer solve is the exact weighted-L1 synchronisation (src/common/l1sync.h, LEMON network simplex); every
 * unsatisfied relation is a reported defect, never a silent repair.  Measured 2026-10-13 with the prototype
 * (scripts/assemble/wrap_index_prototype.py): PHerc0139 4x5x5 97% of kept-piece relations consistent; PHerc1218
 * 87%, the rest in crumple zones (folds, draped voids, Y-junctions) where the laminate is not an integer stack.
 *
 * Inputs are CSV ledgers only (never the ASRs): <run>/hierarchy_nodes.csv, <run>/hierarchy_merges.csv,
 * <inventory>/stage3_poses.csv, stage2_pairs.csv, stage2_layer_hits.csv, stage2_relate.json, and axis.csv. */
#ifndef ASM_WRAP_INDEX_H
#define ASM_WRAP_INDEX_H

#include <stddef.h>
#include <stdint.h>

/* The stage: <run_dir> (a bottom-up run: hierarchy_nodes.csv, hierarchy_merges.csv), <inventory_dir>
 * (stage3_poses.csv, stage2_pairs.csv, stage2_layer_hits.csv, stage2_relate.json), <axis.csv>, <out_dir>.
 * Writes wrap_index.csv (per piece), wrap_relations.csv, wrap_defects.csv, wrap_charts.csv, wrap_index.json
 * (the receipt) and wrap_rows.png (kept pieces on the universal cover).  Deterministic.  Returns 0 on success. */
int AsmWrapIndex_case(const char *run_dir, const char *inventory_dir, const char *axis_csv, const char *out_dir);
/* chart_sites = 1: the audit mode, one gauge per chart with the pieces' own seams as finite relations; the
 * receipt's "within_piece" block counts the pieces that change wrap along a seam. */
int AsmWrapIndex_case_mode(const char *run_dir, const char *inventory_dir, const char *axis_csv, const char *out_dir, int chart_sites);

/* Solve the relations of a CSV (columns site_a,site_b,target,weight anywhere in the header; other columns are
 * ignored) with the exact L1 synchronisation and write site,label to out_csv.  The cross-check against the
 * prototype's HiGHS solution: the objective must agree to the weight rounding.  Returns 0 on success. */
int AsmWrapIndex_l1sync_file(const char *in_csv, const char *out_csv);

int AsmWrapIndex_selftest(void);

#endif
