#ifndef SHEET_MERGE_INCLUDED
#define SHEET_MERGE_INCLUDED

#include <stddef.h>
#include <stdio.h>

/* ============================================================================
 * sheet_merge.h -- block sheet-grid volumes merged into the whole sheet's
 * volume: the Zarr v2 path of scripts/ink/sheet_from_blocks.py merge_block in
 * C (2026-10-28; the PHerc0358 32^3 intake spent 4,959 s copying 381,044
 * chunks in Python).
 *
 * Both arrays are uncompressed uint8 Zarr v2 in C order with '.' keys and
 * chunks (D, C, C) holding the whole depth, as sheet_layers
 * --canvas-to-sheet-zarr writes them: chunk files <array>/0.<cy>.<cx>.  A
 * block occupies the sheet columns [col0, col0 + width).  Only those columns
 * are written, so a chunk shared with a neighbouring block keeps the
 * neighbour's columns.
 *
 * The result is merge_block's, file for file:
 *  - a whole sheet chunk of the block alone (col0 on the chunk grid, a full
 *    chunk inside the block, no sheet chunk there yet) is hard-linked to the
 *    block's file; where the link fails (another drive) and nothing is
 *    there, the file is copied;
 *  - every other block chunk is written column-wise into the one or two sheet
 *    chunks it covers: an existing sheet chunk is read, given the block's
 *    columns and replaced (a fresh file, never written through a hard link);
 *    an absent one is created only when the block's part is not all zero.
 * The counts are merge_block's too: chunks written (merged writes, in the
 * Python's file-name order per sheet chunk, plus copies) and chunks linked.
 * Sheet chunks are independent, so they are processed in parallel (OpenMP,
 * OMP_NUM_THREADS); blocks must be merged one after another.
 * ==========================================================================*/

typedef struct {
    size_t written;   /* chunk files written: merged writes + whole chunks copied after a failed link */
    size_t linked;    /* whole chunks hard-linked to the block's own file */
} SheetMergeStats;

/* Merge one block (block_array, its sheet columns [col0, col0 + width)) into
 * sheet_array.  The arrays must share depth, chunk size and format; the
 * sheet array (its .zarray) must exist.  Returns 0, or -1 with a message on
 * stderr (unreadable or malformed arrays, short chunk files, I/O failures);
 * on failure the sheet array may hold some of the block's chunks. */
int SheetMerge_block(const char *block_array, const char *sheet_array, size_t col0, size_t width,
                     SheetMergeStats *stats);

/* sheet_layers --merge-sheet-blocks <sheet_array> @<list>: the blocks of a list file (lines
 * "<col0> <width> <block_array>", the path last; blank lines skipped) merged in order, one SheetMerge_block each;
 * prints {"blocks": [{"written": n, "linked": n}, ...], "seconds": s} on out.  Stops at the first failure.
 * Returns 0 or 1 (the tool's exit code). */
int SheetMerge_run_list(const char *sheet_array, const char *list_path, FILE *out);

int SheetMerge_selftest(void);

#endif
