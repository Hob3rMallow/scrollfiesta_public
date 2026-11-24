#ifndef ASM_REFINE_INCLUDED
#define ASM_REFINE_INCLUDED

#include <stddef.h>
#include <stdint.h>

#include "asm_types.h"
#include "../common/arena.h"

/* Exact refinement of a chart (2026-11-16, lqa10, vesuvius-c-16; the user: "the original geometry doesn't have enough DOF
 * for SLIM to be happy" and "Do exact for now").
 *
 * 1 -> 4 midpoint subdivision, `levels` times (1..ASM_REFINE_MAX_LEVELS).  Every new vertex is the midpoint of an edge of
 * the level before, each coordinate (float)(((double)a + (double)b) * .5), so the refined faces tile the chart's own
 * triangles: the 3-D surface does not move.  The chart's vertices keep their indices, positions and source ids (vid); new
 * vertices are appended with vid -1.  Faces are ordered so that face j of the input owns refined faces
 * [j*4^levels, (j+1)*4^levels): children of (a,b,c) are (a,ab,ca), (ab,b,bc), (ca,bc,c), (ab,bc,ca), level by level, so
 * every face keeps its winding.  Interpolated linearly at the midpoints: uv and placed_uv (when present), the vertex
 * normal (renormalized), the boundary flag (a midpoint of an edge one face uses), the repaired flag (either end).  The
 * level is written into the flags (ASM_CHART_REFINED_*). */
#define ASM_REFINE_MAX_LEVELS 3

/* 0 = refined, -1 = bad input (levels out of range, an already refined chart, missing arrays, index overflow).  `out` is
 * a copy of `in` with the refined arrays, all allocated in `arena`. */
int AsmRefine_chart(Arena_T arena, const AsmChart *in, int levels, AsmChart *out);

/* The refinement level recorded in the chart's flags (0 = its source faces). */
int AsmRefine_level(const AsmChart *ch);

/* The audit's proof that a refined chart is exactly its source faces refined: recovers the original vertex count (the
 * leading vertices with a source id; every later one must have none) and the original faces (the refinement's corner
 * faces), regenerates the refinement from them and compares faces and positions bit for bit.  1 = exact, with *nv0,
 * *nf0 and *faces0 (in `arena`) set; 0 = not exact (or not refined). */
int AsmRefine_verify(Arena_T arena, const AsmChart *refined, size_t *nv0, size_t *nf0, int32_t **faces0);

int AsmRefine_selftest(void);

#endif
