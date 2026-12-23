#ifndef ASM_SEGMENT_JOIN_INCLUDED
#define ASM_SEGMENT_JOIN_INCLUDED

/* ============================================================================
 * asm_segment_join.h -- cross-segment assembly (2026-11-05, vesuvius-c-4c; the user via vesuvius-c-28: "yes 4c should
 * own cross-segment assembly"; design: output/cross_segment_assembly_20261105/design_note.html).
 *
 * A scroll too large for one sheet is assembled in z-segments. Adjacent segments share ASM_SEGJOIN_SHARED_ROWS cube rows
 * whose cube meshes are the SAME files in both piles: each cube is meshed once. A vertex of a final assembly export is
 * keyed exactly by its cube and its index in that cube's final mesh (stage6_repaired_cube.i32 and
 * _source_vertex.i32 land bit-exactly on the cube mesh's vertex), so the two segments' sheets meet in identical vertices
 * over the shared rows: the join matches them by key, and nothing is searched for.
 *
 * The join fits one 2-D rigid motion per piece pair across a boundary (a reflection where the charts' parities say so),
 * accepts it under the shared seam bound, and lays every connected cross-segment sheet out in one frame along a maximum
 * spanning tree by evidence; a join the tree contradicts is a tear. No mesh is merged or deformed and no segment is
 * rewritten: the outputs are tables a reader applies to each segment's own sheet coordinates.
 * ==========================================================================*/

/* The export of one segment: its final assembly export (stage6_repaired.* and region_pack.csv in assembly_dir, from a
 * bottom-up or a grow-join) and the checkpoint that run read (for its pile). Writes into out_dir:
 *   band_lower.bin, band_upper.bin  every vertex of the pile's lowest / highest ASM_SEGJOIN_SHARED_ROWS cube rows: the key
 *                                   (cube origin, vertex index), chart, piece, parity, 3-D point and sheet point, sorted;
 *   pieces.csv                      every piece of the segment (vertices, charts, sheet box, rows);
 *   segment_export.json             provenance and counts, written last.
 * Each band vertex is certified against its cube's mesh file where the pile's path is readable (the same 3-D point,
 * bit for bit); one that differs refuses the export. 0 = written. */
int AsmSegJoin_export_case(const char *assembly_dir, const char *checkpoint, const char *out_dir);

/* The join of segment exports (any number, any order): every boundary (one segment's upper band and another's lower
 * band over the same rows), the global layout and its tears, written into out_dir: cross_joins.csv, boundaries.csv,
 * boundary_pieces.csv, layout.csv, components.csv, tears.csv and segment_join.json (last). The tables are the same
 * bytes for the inputs in any order. 0 = written. */
int AsmSegJoin_join_case(const char *out_dir, int n_exports, const char *const *export_dirs);

/* (2026-11-29) The assembly MERGE (asm_assembly_merge.inc): n section checkpoints whose piles share cube rows as ONE
 * checkpoint at out_path, for one grow-join over all of them. Inputs in priority order: a cube in several piles keeps the
 * first input's charts; a later input's identical chart there is an alias, any other is dropped; each own chart keeps its
 * section's layout; a seam from an own chart to an alias (the section boundary) is kept on the kept chart as a recorded
 * tear for the grow-join's joins. Writes <out_path>.merge.json with every count after the checkpoint. 0 = written. */
int AsmMerge_case(const char *out_path, int n_inputs, const char *const *inputs);
int AsmMerge_selftest(void);

int AsmSegJoin_selftest(void);

#endif
