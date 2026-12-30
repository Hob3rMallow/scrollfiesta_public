#ifndef ROLL_TABLE_INCLUDED
#define ROLL_TABLE_INCLUDED

#include <stddef.h>
#include <stdint.h>
#include "../common/arena.h"

/* ============================================================================
 * roll_table.h -- named arrays of plain records in one file: the measured
 * tables that strip_unroll reads, and the plan it writes.
 *
 * File, little-endian:  "ROLLTAB1", uint32 sections; then per section
 *   char name[16] (zero padded), uint32 record bytes, uint32 zero,
 *   uint64 count, record * count bytes.
 * A reader asks for a section by name and record size, so a table written for
 * another record layout is refused instead of misread.
 * ==========================================================================*/

typedef struct RollTable *RollTable_T;

typedef struct RollSection {
    const char *name;           /* at most 15 characters */
    size_t      record, count;
    const void *data;
} RollSection;

/* Load a file into the arena.  0; -1 when it cannot be read or is cut short. */
int RollTable_load(Arena_T arena, const char *path, RollTable_T *out);

/* The records of a section and their number.  NULL when the section is missing or its records have another size (an
 * empty section gives a pointer and count 0). */
const void *RollTable_get(RollTable_T table, const char *name, size_t record, size_t *count);

/* Write the sections (through <path>.part).  0 / -1. */
int RollTable_save(const char *path, const RollSection *section, int n_sections);

/* Round trip, wrong record size, a file cut short; scratch in dir.  0 = pass. */
int RollTable_selftest(const char *dir);

#endif
