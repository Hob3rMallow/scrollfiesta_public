#ifndef SHEET_COLOUR_INCLUDED
#define SHEET_COLOUR_INCLUDED
/* Native bounded sampling of decoupler colours on actual tifxyz render rays.
 * Output: int8 [2,h,w], inward/outward offsets; zero = no evidence. Caller
 * unreflects sheet coordinates and caches with geometry/colour provenance. */
int SheetColour_window(const char *segment, const char *colours,
                       int y, int x, int h, int w, const char *output);
/* Candidate sampler: cut when any positively weighted trilinear support voxel
 * has another positive colour. Same anchor/protected centre as nearest mode. */
int SheetColour_window_footprint(const char *segment, const char *colours,
                                int y, int x, int h, int w, const char *output);
int SheetColour_selftest(void);
#endif
