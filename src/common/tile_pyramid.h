#ifndef TILE_PYRAMID_INCLUDED
#define TILE_PYRAMID_INCLUDED

#include <stddef.h>
#include <stdint.h>
#include "arena.h"

/* ============================================================================
 * tile_pyramid.h -- very large tiled TIFF pages (a whole roll at full size: 193,000
 * x 64,000 px, 512 px deflate tiles, half-size levels as SubIFDs).
 *
 * Reading: every tile of a range of lines is decoded once, in parallel, and
 * handed to a function; several pages of the same size and tile grid can be read
 * side by side.  Writing: lines go in from the top; full tile rows are deflated
 * in parallel and written, and every level is made from the one above it: the
 * mean of 2 x 2 px, of the px there are at an odd edge, half rounded up (as
 * Pillow's Image.reduce(2)).  Nothing holds a whole page.
 * ==========================================================================*/

enum { TILE_PYRAMID_SIDE_MAX = 4 };     /* pages read side by side */

typedef struct TilePageInfo {
    int32_t w, h, tile;                 /* tiles are square */
    int32_t bytes;                      /* per pixel: 1 gray, 2 uint16, 3 RGB */
} TilePageInfo;

/* px[k]: the tile of page k, `tile` px wide (its line = tile * bytes); only w x h of it lie on the page, from (x, y).
 * Called from several threads at once, once per tile. */
typedef void (*TileFn)(void *ctx, int32_t x, int32_t y, int32_t w, int32_t h, const uint8_t *const *px);

/* 0; -1 when the file is not a page of square contiguous tiles of 8-bit gray, 16-bit gray or 8-bit RGB. */
int TilePyramid_info(const char *path, TilePageInfo *info);

/* Decode the tiles that touch lines [y0, y1) of the first page of every file.  0; -1 on a read error or when the pages'
 * tile grids differ (then some calls may have been made). */
int TilePyramid_each(const char *const *path, int n_paths, int32_t y0, int32_t y1, TileFn fn, void *ctx);

typedef struct TilePyramid *TilePyramid_T;

/* A new page of w x h px (bytes 1 or 3 a px) written to <path>.part; levels are added until one fits into 4 x 4 tiles,
 * at most 8 in all.  A uint16 page (bytes 2) holds codes, of which a mean makes no sense: it gets no levels. */
int TilePyramid_open(Arena_T arena, const char *path, int32_t w, int32_t h, int32_t bytes, int32_t tile,
                     const char *description, TilePyramid_T *out);

/* The next n lines (stride bytes apart). */
int TilePyramid_lines(TilePyramid_T p, const uint8_t *px, int32_t n, size_t stride);

/* Finish: every line must have come; the levels are written and the file gets its name.  0 / -1; frees the writer's
 * handle either way. */
int TilePyramid_close(TilePyramid_T *p);

/* Pages of odd sizes come back exactly, their levels too; a page cut short is refused; scratch in dir.  0 = pass. */
int TilePyramid_selftest(const char *dir);

#endif
