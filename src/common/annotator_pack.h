#ifndef ANNOTATOR_PACK_INCLUDED
#define ANNOTATOR_PACK_INCLUDED

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

/* ============================================================================
 * annotator_pack.h -- the pixel work of an annotator line pack in C
 * (2026-10-28; scripts/ink/readerv2_annotate.py build_region, stacks_one_pass,
 * read_rect, to_crop, save_npy, write_ct_view and ink_mask_view.write_validity).
 *
 * `sheet_layers --annotator-pack <job.json>` builds the files of a batch of
 * regions (the lines of one sheet volume that build() takes at once):
 *   stack.npy     stack mode: the (D, h, w) uint8 stack, np.save's bytes (a
 *                 v1.0 header with numpy's growth padding), written through
 *                 stack.part.npy; window mode writes none and removes old ones
 *   valid.png     the crop's valid mask (0/255, 8-bit gray)
 *   valid.tif     the same mask 0/1, BigTIFF, deflated 256 x 256 tiles, the
 *                 description {"shape", "schema", "source_png_sha256", "axes"}
 *                 of ink_mask_view.write_validity
 *   sheet_ct.tif  the CT view: the max over the 9 centre layers zeroed off
 *                 the surface ('stack'), or the CT page through the fragments
 *                 ('page' / 'bake'); deflated strips of ~256 KB, as tifffile
 * Pixel values are the Python's exactly; the deflate streams (zlib, level 6,
 * independent strips/tiles compressed in parallel) are not byte-compared.
 *
 * The sheet volume is read in ONE pass over its chunk files in their on-disk
 * order (the file id the NTFS assigned at creation, as Python's st_ino sort),
 * every chunk read once and scattered into every region that takes it; a
 * window-mode line, which keeps only its CT view, reads only the 9 centre
 * layers of each chunk.  A region whose crops overlap is read fragment by
 * fragment in order instead (later fragments overwrite earlier ones), as
 * build_region does.  The volume must be uncompressed uint8 Zarr v2, C order,
 * chunks holding the whole depth (readerv2_annotate.one_pass_ready).
 *
 * Rasters (the mask, a CT page) are readerv2_annotate.raster()'s sources: a
 * uint8 TIFF page (strips or tiles, any libtiff codec), a block-mask manifest
 * (block_mask.BlockMask: blocks [col0, rows, cols, tiff], zero elsewhere and
 * below a short block), and optional close-up windows appended past the
 * columns (Appended: [col0, tiff], each from row 0, the later one on top).
 * Each is read window by window through a bounded cache of decoded strips or
 * tiles; nothing whole-sheet is decoded.
 *
 * The job (written by readerv2_annotate.native_pack):
 * {"schema": "annotator-pack-job-v1", "pass_threads": 8, "regions": [
 *   {"name", "dir", "w", "h", "volume" (the array directory),
 *    "mode": "stack" | "window", "ct_view": "stack" | "page" | "bake",
 *    "ct_page": RASTER or null, "mask": RASTER, "disjoint": true | false,
 *    "fragments": [[c0, r0, c1, r1, s0, t0, s1, t1, rot, flip], ...]}, ...]}
 * RASTER = {"tiff": path} | {"blocks": {"shape": [H, W], "blocks":
 *   [[col0, rows, cols, path], ...]}}, plus "appended": [[col0, path], ...].
 * Prints {"regions": [{"name", "surface_px", "valid_png_sha256", "ct_view",
 * "stack", "seconds"}], "pass": {...}, "seconds"} on out.
 * ==========================================================================*/

/* Build the job's packs.  0, or 1 with a message on stderr (the tool's exit code). */
int AnnPack_run(const char *job_path, FILE *out);

/* ---- the pack's writers, for every tool that writes pack files (2026-10-28: the accept's blit_line / blit_stack
 * in C reuses them, so a pack the builder wrote and one the accept rewrote are written alike) ---- */

/* np.save's v1.0 header of a C-order array (descr e.g. "|u1", "<f2"; ndim 1..3) into buf: the sorted dict, numpy's
 * growth padding for the first axis, spaces to a 64-byte boundary, a newline.  Its length, 0 when it cannot be. */
size_t AnnPack_npy_header(char *buf, size_t cap, const char *descr, const size_t *shape, int ndim);
/* np.save(path, array)'s bytes (data: the array's `bytes` bytes, C order): large sequential unbuffered writes on
 * Windows (save_npy), the size and header checked; a buffered write elsewhere or when that fails.  0 / -1. */
int AnnPack_write_npy(const char *path, const void *data, size_t bytes, const char *descr, const size_t *shape,
                      int ndim);
/* An 8-bit gray PNG (non-interlaced; filter None for the first row, Up after it; zlib level
 * ANNOTATOR_PACK_DEFLATE_LEVEL; IDAT chunks of ANNOTATOR_PACK_PNG_IDAT bytes).  mask01: the image is a 0/1 mask,
 * written 0/255 (valid.png).  sha_hex (or NULL) gets the file's SHA-256.  0 / -1. */
int AnnPack_write_png(const char *path, const uint8_t *img, size_t w, size_t h, int mask01, char sha_hex[65]);
/* A uint8 page in tifffile's layout: deflated strips of max(1, ANNOTATOR_PACK_STRIP_BYTES / w) rows (tile 0;
 * classic TIFF: sheet_ct.tif, maps/*.tif) or zero-padded tile x tile tiles (valid.tif: BigTIFF, compression 32946),
 * compressed on the OpenMP workers and written in order; desc is the ImageDescription ({"shape": [h, w]} for
 * tifffile's readers).  Writes path itself: the caller writes a temporary and renames it.  0 / -1. */
int AnnPack_write_tiff(const char *path, const uint8_t *img, size_t w, size_t h, size_t tile, int bigtiff,
                       int compression, const char *desc);
/* write_ct_view's 'stack' view: ct = the max over the centre layers (D / 2 +- ANNOTATOR_PACK_CT_HALF) of a
 * (D, hw) stack, zeroed where valid01 is 0. */
void AnnPack_ct_view(const uint8_t *stack, size_t D, size_t hw, const uint8_t *valid01, uint8_t *ct);

int AnnPack_selftest(void);

#endif
