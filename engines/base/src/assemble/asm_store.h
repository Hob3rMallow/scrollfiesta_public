#ifndef ASM_STORE_INCLUDED
#define ASM_STORE_INCLUDED

#include <stddef.h>
#include <stdint.h>

#include "../common/arena.h"
#include "asm_types.h"

/* ============================================================================
 * asm_store.h -- per-cube chart store on disk.
 *
 *   <dir>/<cube_id>.asc     fixed-width little-endian binary, one file per
 *                           cube, published by atomic rename.
 *
 * The store makes every stage resumable and keeps the run's memory bounded
 * by what a stage needs: stage 1 writes charts as it finishes each cube,
 * later stages read them back.  Extras are the same records with flags.
 *
 * IDENTITY.  A record is only reusable for the SAME input and the SAME
 * cleaning: every file carries the source mesh's path, size and mtime and a
 * fingerprint of the cleaning options + ASM_STORE_CODE_VERSION, and a read
 * with a different identity reports the record stale (-2) instead of
 * reusing it (reviewer, 2026-09-09: resume validated nothing).  Bump
 * ASM_STORE_CODE_VERSION whenever asm_clean / asm_flatten change what they
 * write.
 * ==========================================================================*/

#define ASM_STORE_CODE_VERSION "asm-clean-2026-10-05-sliver-slit-closures"

/* FNV-1a of a text: the caller composes the cleaning options into it */
uint64_t AsmStore_fingerprint(const char *text);

int AsmStore_write_cube(const char *dir, const char *cube_id,
                        const char *src_path, uint64_t fingerprint,
                        const AsmChart *charts, size_t n);

/* Reads the charts of one cube into `arena`.  Returns 0; -1 when the file is
 * absent or malformed; -2 when it was written for another source file (path,
 * size or mtime) or another fingerprint (out_n is then 0). */
int AsmStore_read_cube(Arena_T arena, const char *dir, const char *cube_id,
                       const char *src_path, uint64_t fingerprint,
                       AsmChart **out_charts, size_t *out_n);

int AsmStore_exists(const char *dir, const char *cube_id);

int AsmStore_selftest(void);

/* Complete native placement/repair checkpoint. Preserves global float64 UV,
 * omitted charts, source frames and the entire proposal ledger. A versioned
 * ABI header and payload SHA reject incompatible or damaged snapshots.
 * v2 also retains opaque, uncommitted repair state under the same checksum;
 * v1 remains readable and is written when no such state exists. */
int AsmStore_write_run(const char *path, const AsmRun *run);
/* Explicit ASMGPH01 graph/tree artifact with external geometry. All chart
 * pointers must be NULL, counts stay intact. Dense ASR readers reject it;
 * verified indexed graph reads may restore its metadata. */
int AsmStore_write_run_metadata(const char *path,const char *index_path,const AsmRun *run);
/* Stream an ASR from chart references. The reader returns geometry for one
 * chart, valid until its next call; every scalar chart header must match run.
 * Only the caller's graph and one chart need to be resident. A failed reader
 * never replaces the destination checkpoint. */
typedef int (*AsmStoreChartReader)(void *context,size_t chart,const AsmChart **out);
int AsmStore_write_run_reader(const char *path,const AsmRun *run,AsmStoreChartReader reader,void *context);
/* Also publish the verified chart index during that write, avoiding a second
 * full source scan. A NULL reader uses the run's resident chart arrays. */
int AsmStore_write_run_indexed(const char *path,const char *index_path,const AsmRun *run,
                               AsmStoreChartReader reader,void *context);
int AsmStore_read_run(const char *path, AsmRun *run);
/* The run without any chart geometry: every chart header, relation,
 * correspondence, layer and resume record, with every chart array NULL.
 * Chart arrays are skipped, not read, so the payload digest is NOT verified;
 * pair it with AsmStore_read_run_subset of the same file. AsmChart_in_layout
 * needs a UV array, so has_uv (optional, n_charts entries in run->arena)
 * reports which charts carry one in the file. */
int AsmStore_read_run_graph(const char *path, AsmRun *run, uint8_t **has_uv);
/* The full run with geometry only for charts where keep[c] is nonzero; the
 * others arrive with every array NULL. Every byte is still read and the
 * payload digest verified, so a damaged file is refused exactly as by
 * AsmStore_read_run. keep has n_charts entries; NULL keeps every chart. */
int AsmStore_read_run_subset(const char *path, AsmRun *run, const uint8_t *keep);
/* The pile alone (2026-11-05): the cube records at the head of any checkpoint, in arena; the payload digest is NOT
 * verified and nothing after the pile is read. cube_size (optional) receives the run's cube edge. */
int AsmStore_read_pile(const char *path, Arena_T arena, MeshPileEntry **pile, size_t *n_cubes, double *cube_size);

/* Immutable assembly inputs: create a checksum index while reading the source
 * once, then verify/read only the chart records a map job actually uses.
 * The graph and each chart have separate SHA256 digests. An indexed read does
 * not certify untouched charts; the complete source was certified at indexing.
 * The index is itself checksummed and binds the source size and payload digest. */
typedef struct AsmStoreIndex AsmStoreIndex;
int AsmStore_read_and_index(const char *path, const char *index_path, AsmRun *run);
/* Verify and index every source byte without retaining chart geometry. Peak
 * storage is graph metadata plus a fixed streaming buffer, not mesh size.
 * Indexed chart reads perform face-index validation when geometry is loaded. */
int AsmStore_index_only(const char *path, const char *index_path, AsmRun *run, uint8_t **has_uv);
AsmStoreIndex *AsmStore_open_index(Arena_T arena, const char *path, const char *index_path);
int AsmStore_index_graph(const AsmStoreIndex *index, AsmRun *run, uint8_t **has_uv);
int AsmStore_index_chart(const AsmStoreIndex *index, size_t chart, Arena_T arena, AsmChart *out);
/* An ASMSRC01 source graph owns its complete graph/witness tables, but each
 * chart's geometry comes from an immutable indexed child. References can be
 * nested; chart ids/cube ids and other graph state belong to the parent.
 * Child payload/index digests are part of the parent's own checksum. This is
 * a storage operation, not certification of the caller's witness remapping.
 * The graph must have NULL chart arrays and no private repair resume state.
 * Dense readers deliberately reject it; indexed planning/map/reduce reads it.
 * The writer verifies child graphs, sizes and physical chart metadata, never
 * scans/copies descendant geometry. Existing outputs survive invalid inputs. */
typedef struct AsmStoreSource {const char *path,*index;} AsmStoreSource;
typedef struct AsmStoreChartRef {uint64_t source,chart;} AsmStoreChartRef;
int AsmStore_write_reference_graph(const char *path,const char *index_path,const AsmRun *graph,
    const AsmStoreSource *sources,size_t source_count,const AsmStoreChartRef *refs);
/* Explicit source-catalog CLI. sources.tsv has path<TAB>index per line;
 * chart_map.csv has header chart,source,source_chart and exactly one row per
 * parent chart. The parent graph/index supplies all boundary obligations. */
int AsmStore_reference_case(const char *graph_path,const char *graph_index,const char *source_list,
    const char *chart_map,const char *output,const char *output_index);
/* Compact, independently indexed geometry for a selected chart set. Only
 * internal relations/layer pairs are copied; external obligations still
 * belong to the parent graph, so this is NOT a global assembly certificate.
 * global (optional) maps local chart ids back to the immutable source. */
int AsmStore_index_subset(const AsmStoreIndex *index, const AsmRun *graph, const uint8_t *keep,
                          AsmRun *out, size_t **global);
/* The same deterministic graph projection, without loading chart arrays.
 * The caller retains the parent graph and all external obligations. */
int AsmStore_graph_subset(const AsmRun *graph,const uint8_t *keep,AsmRun *out,size_t **global);
/* The same compact subset bytes, streamed directly to disk. out retains only
 * metadata; geometry is verified and freed chart by chart while writing. */
int AsmStore_write_index_subset(const char *path,const AsmStoreIndex *index,const AsmRun *graph,
                                const uint8_t *keep,AsmRun *out,size_t **global);

#endif
