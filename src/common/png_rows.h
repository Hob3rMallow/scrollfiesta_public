#ifndef PNG_ROWS_INCLUDED
#define PNG_ROWS_INCLUDED

#include <stdint.h>
#include "arena.h"

/* Sequential row reads of a non-interlaced 1-bit or 8-bit grayscale PNG with bounded memory: the strip masks of the
 * annotator (a line's valid.png, up to 306,615 x 14,417 px on the PHerc0358 32^3 sheet) are never decoded whole.
 * Open checks the header and every chunk's CRC over the whole file (as the Python side's PIL verify did) and keeps
 * the IDAT chunk offsets; rows are then inflated one at a time.  The C port of the annotator's validated reader
 * (src/annotator/ann_io.cpp png_read_gray8_rows), with 1-bit masks added (2026-10-28, the close-up stage port). */
typedef struct PngRows *PngRows;

/* 0 and the reader in *out (its state in the arena; PngRows_close releases the file), -1 for a file that is not
 * such a PNG or is corrupt. *w, *h get the image size. */
int PngRows_open(Arena_T arena, const char *path, PngRows *out, int *w, int *h);

/* The next row, one byte per pixel (the 8-bit value, or 0/1 for a 1-bit mask), into row[0..w). 0 = success,
 * -1 past the last row or for short / corrupt image data. */
int PngRows_next(PngRows r, uint8_t *row);

/* The index of the row the next PngRows_next returns. */
int PngRows_row(const PngRows r);

void PngRows_close(PngRows r);

int PngRows_selftest(void);

#endif
