#ifndef PIPELINE_CONSTANTS_INCLUDED
#define PIPELINE_CONSTANTS_INCLUDED

/* Pre-Step 0 — Voxel denoise (tunnel removal) */
#define TUNNEL_GAP_FILL_THRESH   4   /* min 6-conn FG neighbors to fill BG voxel */
#define TUNNEL_GAP_FILL_ITERS   10   /* max gap-fill passes */
#define TUNNEL_BG_CC_MAX        27   /* max BG CC size to fill (26-conn) */
#define MORPH_CLOSE_ITERS        3   /* multi-pass morph close iterations */
#define SIMPLE_FILL_MIN_FG       4   /* min FG 6-conn neighbors to be candidate */
/* F0-inner mask boundary candidate, 9.362um native data. Geometry is enabled
 * explicitly by --surface f0-inner; the historical midpoint remains default. */
#define PR_RECTO_HALF_SAMPLES 24
#define PR_RECTO_SAMPLES (2 * PR_RECTO_HALF_SAMPLES + 1)
#define PR_RECTO_STEP 0.25
#define PR_RECTO_SEED_REACH 1.5
#define PR_RECTO_MAX_THICKNESS 6.0
#define PR_RECTO_MAX_MOVE 4.0
#define PR_RECTO_MIN_RADIAL_COS 0.15
#define PR_RECTO_MIN_FACE_RATIO 0.1
/* CT-weighted LOP/MLS (experiment, armed by VES_CT_WEIGHTED_LOP=1): the
 * voxel-centre cloud is weighted by raw-CT brightness inside the predicted
 * shell so the projected surface sits on the papyrus centre instead of the
 * shell's own midsurface (measured 2026-09-03: 57% of ribbon vertices sit in
 * the dark gap 2.5 vox inside the sheet, only 20-28% within 1 vox of the
 * sheet centre).  w = FLOOR + (1-FLOOR) * clamp((raw-LO)/(HI-LO), 0, 1)^GAMMA. */
#define EXTRACT_CT_LOP_LO       47.0f
#define EXTRACT_CT_LOP_HI      193.0f
#define EXTRACT_CT_LOP_GAMMA     2.0f
#define EXTRACT_CT_LOP_FLOOR     0.05f
#define SIMPLE_FILL_MAX_ITERS   20   /* max iterations for simple-point fill */
#define BRIDGE_FILL_REACH       10   /* max distance to check for opposing FG */
#define GENUS0_BBOX_PAD          2   /* voxel padding around component bbox */
#define GENUS0_MAX_ITERS       200   /* max thinning passes for genus-0 */
#define GENUS0_MAX_FILLABLE  15000000  /* skip genus0 if >15M fillable voxels */

/* Pre-Step 0 — Garbage prediction rejection (input validation).
 * Reject cubes whose prediction is a big SOLID slab/rectangle (nnUNet failure)
 * rather than thin recto-surface sheets. Two AND-combined signals; tuned
 * conservatively (only reject unambiguous slabs). See src/extract/pred_reject.c.
 * Calibrated 2026-06-03 on the PHerc0139-4x21x21 grid (4 labelled garbage cubes
 * vs the real dense tangle z04736_y04608_x03968). */
#define GARBAGE_ERODE_R          2     /* 3D 6-conn erosion passes (thickness probe) */
#define GARBAGE_ERODE_MAXPASS   16     /* cap passes when measuring max_thickness */
#define GARBAGE_INTERIOR_FRAC  0.50f   /* reject needs >= this frac of FG surviving erosion.
                                        * Calibration found a clean EMPTY gap on the grid:
                                        * real cubes <=0.32, garbage slabs >=0.68. 0.50 sits
                                        * dead-centre for maximal margin both ways. */
#define GARBAGE_INTERIOR_MIN  2000     /* ...and >= this many surviving voxels (abs floor) */
#define GARBAGE_RECT_AREA_FRAC 0.10f   /* slice's largest comp >= this frac of slice area */
#define GARBAGE_RECT_FILL      0.75f   /* ...AND fills >= this frac of its bbox (solid rect) */
#define GARBAGE_RECT_FRAC      0.20f   /* reject needs >= this frac of slices be rect frames */
#define GARBAGE_RECT_RUN        12     /* ...AND a run of >= this many consecutive rect frames */

/* Step 0 */
#define MIN_CC_SIZE          500    /* voxels - discard smaller components. Also
                                     * the "empty garbage" floor: a cube whose
                                     * LARGEST 6-conn component is below this can
                                     * never mesh, so pred_reject rejects it
                                     * pre-spawn (sibling of the solid-slab reject)
                                     * rather than mesh to a guaranteed empty FAIL. */
#define CLEANUP_MICRO_HOLE_MAX 6   /* max boundary loop verts for fill */
#define MIN_FRAGMENT_FACES   100    /* discard sub-components smaller */
#define RESPLIT_MIN_COMP_VERTS 200  /* mesh_resplit: re-mesh a connectivity-component
                                     * only if it has >= this many verts (smaller
                                     * disconnected fragments are dropped) */
#define KIBBLE_AREA_FRAC     0.02f  /* component_cull: drop connectivity-components
                                     * whose surface area is < this fraction of the
                                     * total meshed cube area (post hole-fill/CVT) */

/* Step 0 — MLS-midpoint projection (LOP family, μ=0). Collapses the
 * MC double-envelope to its single-sided centerline. Halo-deterministic:
 * neighbour set at each vertex depends only on the halo-fixed point cloud
 * within MLS_PROJECT_RADIUS_VOX. Constants must satisfy
 *   MLS_PROJECT_RADIUS_VOX + 1 <= halo_voxels
 * so a vertex inside the cube never queries a neighbour outside the halo.
 * Satisfied since 2026-05-29: the halo default was raised to 13 (>= 12+1) so
 * near-seam boundary verts get full two-sided support and adjacent cubes
 * converge to the same height (no seam walls).
 * See plan: the-main-problem-with-composed-badger.md */
#define MLS_PROJECT_RADIUS_VOX  8.0f  /* Wendland kernel radius (voxels).
                                       * Two bounds (scripts/extract/
                                       * band_geometry_survey.py): COLLAPSE --
                                       * R >= ~1.7x the predicted band's
                                       * thickness, so the tail still weighs
                                       * the far envelope face; ISOLATION --
                                       * the neighbouring sheet's near face
                                       * beyond ~0.75 R.  2026-10-20: 12 -> 8.
                                       * At 12 the kernel reached the next
                                       * sheet in PHerc0358 (bands 2-4.5 vox,
                                       * spacing p10 8 vox) wherever two sheets
                                       * share a CC component and projected
                                       * both onto a surface in the gap: offset
                                       * duplicate copies at cube faces and
                                       * tangled neighbours.  At 8 (halo 13,
                                       * TRIM_CLIP_AT_BOX, seam pin kept), area
                                       * on a predicted band: PHerc0358 4x5x5
                                       * 89.9 -> 95.9%, known-good PHerc0139
                                       * 4x5x5 95.7 -> 98.5%; face duplicates
                                       * 1.19 -> 0.10% and 0.34 -> 0.01%.
                                       * REGIME-BOUND (vox, so scan-resolution
                                       * dependent): windows 0358 7.5..6.7
                                       * (empty; 8 keeps collapse), 0139
                                       * 6.7..10.  Re-survey new scan types. */
/* Iterative LOP with tangent-plane projection (V' = V − ((V−C)·N) N).
 * Each iter only moves vertices perpendicular to the local sheet normal,
 * so in-plane geometry is preserved across iterations regardless of
 * how the cloud's center of mass drifts. Multi-iter LOP converges the
 * point cloud to near-zero through-thickness (~0.01 vox at ITERS=100)
 * without the catastrophic in-plane shrinkage that centroid replacement
 * suffers at high iter counts. Step0 ping-pongs between mls_verts and
 * a scratch buffer so the read/write aliasing doesn't corrupt the
 * per-vertex result; normals are computed every iter (not just the
 * last) because tangent projection needs them. */
#define MLS_PROJECT_ITERS       5    /* 2026-05-29: cut 30->5. Overlap-split +
                                      * per-sheet re-LOP now carries flatness;
                                      * a single global pass no longer has to
                                      * over-flatten, and 5 tangent-plane iters
                                      * suffice for BPA -- ~6x faster Step 0. */
#define MLS_RESPLIT_ITERS      20    /* 2026-06-03: the re-LOP-from-original after a
                                      * split (mesh_resplit) carries the FINAL per-sheet
                                      * flatness, so it gets more passes than the
                                      * speed-sensitive extract LOP. Raised 5->10->20 to
                                      * smooth residual through-thickness "lumps" left on
                                      * post-split components (sheets 1/2 of
                                      * z04736_y04224_x01920 still bumpy at 10). */
/* MLS kernel accumulation (2026-10-06).  1 = the AVX2 kernel forms r^2 and the
 * second-moment sums with FMA (one rounding instead of two).  The double moments
 * then differ from the two-rounding kernel in their last bits; the float32
 * positions and normals the projection returns absorb that (bit-identical on
 * every cube of the mls_bench and parity-bench sets, 2026-10-06), but it is not a
 * proof: a rare cube can differ by one float ulp.  0 = the bit-exact kernel.
 * Paired kernel speedup in the production regime (SMT siblings busy): 1.13x
 * exact (FMA 4t+1, double SoA, cell-order queries, tail mask on the last batch
 * only), 1.26x with this on (scripts/extract/mls_bench.c). */
#define MLS_FMA_ACCUMULATE     1

/* Seam-band pin (cross-cube convergence). Extract MLS-projects owned verts within
 * MLS_PROJECT_RADIUS_VOX of the cube boundary with HALO (two-sided) support, so
 * adjacent cubes agree on the seam geometry. The post-split re-LOP passes
 * (resurface_own, remesh_pieces) re-MLS the seam WITHOUT the halo and drift it
 * independently per cube, breaking that agreement (the welded "offset" / high-
 * lambda good-join). Pin verts within this band of the owned-box boundary at their
 * extract positions through every re-LOP. Env VES_SEAM_PIN_OFF disables;
 * SEAM_PIN_BAND_VOX overrides the width. */
#define SEAM_PIN_BAND_VOX  MLS_PROJECT_RADIUS_VOX

/* Winding-gate default tolerance, in TURNS about the umbilicus. The seam-bridge
 * winding gate rejects a bridge whose winding phase w = r/pitch - theta/2pi
 * differs by more than this between front edge and candidate. At seam-bridge
 * scale (1-3 vox chords) this is effectively a radial gate of tol*pitch vox.
 * 2026-07-08 A/B on the core-containing 4x5x5 (true pitch ~9.5 vox): with the
 * seam pin ON, ungated = 27 cross-wrap handles; effective 2.0-2.5 vox (this
 * tol at the swept pitches) = 4-5 handles, +0.3-1.3k unpaired; looser 3.5 vox
 * = 9. On non-core dumps 2.0 vox zeroes all handles. Residual core handles are
 * sub-gate wrap contacts -> need a fusion-line cutter, not a tighter radius
 * (tightening to 1.5 vox only fragments). Env SEAM_WIND_TOL overrides.
 *
 * 2026-07-22 raised 0.25 -> 0.35 for the CVT-coarse pipeline. At CVT edge
 * lengths (~8-12 vox, refined to 3.5 at the seam) the within-wrap radial WOBBLE
 * of a single sheet across a seam reaches ~2.85 vox -- above 0.25*9.5=2.4 vox --
 * so the bridge-face FILTER (ball_pivot.c) dropped the seam faces needed to weld
 * two charts of the SAME wrap, leaving intra-sheet splits (wind_audit: the
 * dominant #0<->#2 split, dw=-0.12, unbridged). 0.35 (=3.3 vox) clears the
 * wobble while staying under the 0.40 hard cap that guards the ~0.50 delamination
 * membrane. Faithful grid_weld A/B (8-cube L1 node, full recoarsen+band-CVT):
 * split_comp_pairs 10->5, FULL-TURN fusions 4599->4620 (flat), MANIFOLD; core
 * node (r~99): fusions 572->556 (down), splits unchanged. No fusion cost at mid
 * OR core. See [[project_wind_audit_topology]]. */
#define SEAM_WIND_TOL_DEFAULT_TURNS 0.35

/* Winding-gate HARD cap, in turns: reject a seam bridge whose phase gap
 * exceeds this REGARDLESS of chord direction. The radial-dominance conjunct
 * exempts lateral chords so grazing-seam closures can weld, but that lane
 * also re-admitted lateral CROSS-LAYER stitches: at a delaminated sheet
 * (same sheet, two predicted surfaces ~half a pitch apart -- observed
 * |dw| = 0.50 at the z4608/y3584/x3072 corner, "red-to-pink puddle") the
 * bridge laid a flat membrane between the two layers. Same-wrap grazing
 * offsets stay under ~0.3 turn (seam disagreement <= ~3 vox radial; in-sheet
 * motion in a grazing zone is radial-free), folds sit at ~0, so 0.4 turn
 * separates every legitimate closure from the cross-layer/next-wrap step.
 * Env SEAM_WIND_HARD_TOL overrides. */
#define SEAM_WIND_HARD_TOL_DEFAULT_TURNS 0.40

/* Phase-2 sheet-correspondence re-weld (src/remesh/sheet_reweld.c). After the
 * conservative phase-1 seam bridge, recover legit same-sheet closures it gated
 * (divots) by confirming a 1:1 sheet correspondence across each seam and
 * permissively re-welding each confirmed pair on a cloud restricted to those
 * two sheets. Correspondence evidence = phase-1 bridge VOTES (each phase-1
 * bridge face voting for the sheet-pair it joins) weighted vs geometric near-
 * seam boundary OVERLAP; a pair is confirmed only when it is the mutual-best
 * match with the runner-up below MARGIN_FRAC (one sheet and ONLY one). The pair
 * weld runs with the winding gate OFF (cloud restriction is the safety) and a
 * wider ball (RHO_MAX) to span the divot gaps. */
#define SHEET_REWELD_OVERLAP_R    3.0   /* boundary-overlap match radius (vox) */
#define SHEET_REWELD_VOTE_WEIGHT  2.0   /* one phase-1 vote vs one overlap match */
#define SHEET_REWELD_MIN_SCORE    8.0   /* min combined evidence to confirm */
#define SHEET_REWELD_MARGIN_FRAC  0.5   /* runner-up < this * best, both sides */
#define SHEET_REWELD_RHO_MAX      6.0f  /* wider ball for the permissive weld */
#define SHEET_REWELD_BAND         6.0f  /* seam band (match phase-1) */
#define MLS_RESPLIT_ASSIGN_MARGIN_VOX 1.5f
#define MLS_RESPLIT_ASSIGN_SLACK_VOX 1.0e-3f /* bound slack of the fast assignment's
                                           * other-piece query: covers float rounding
                                           * of best+margin; decisions are identical
                                           * (2026-10-04)                            */
                                     /* 2026-06-03: re-LOP point->piece assignment
                                      * margin. A parent original point is assigned
                                      * to its NEAREST split piece only when the
                                      * next-nearest piece is at least this much
                                      * farther; otherwise the point straddles the
                                      * split seam (or belongs to an adjacent
                                      * close-wrap ~2-3 vox away) and is DROPPED,
                                      * not vacuumed in. Stops the re-LOP+re-BPA
                                      * from grabbing the other wrap and folding the
                                      * sheet (the step7_cc_bpa_003 fold). 0 = old
                                      * greedy nearest-vertex (no margin). */
#define MLS_WELD_EPS_VOX        0.25f /* merge verts within this distance
                                       * after MLS projection. raw-snap will
                                       * later pull the merged vert onto the
                                       * NN prediction, so coarse weld is OK. */
#define MLS_MIN_NEIGHBOURS       4    /* below this, leave vert in place
                                       * (rare — only at extreme corners). */

/* Step 0 — Ball-Pivoting Algorithm (Bernardini 1999). Triangulates the
 * LOP-collapsed oriented point cloud into a manifold mesh. Replaces
 * the marching-cubes + backface-cull pair: voxel-center sampling gives
 * a single-layer point cloud (no double envelope to undo), LOP smooths
 * it, BPA stitches it. Pivot radius needs to be > 1 vox (the voxel-
 * center grid spacing) so the ball sees enough neighbours to pivot
 * smoothly, but small enough that the empty-ball test still discrim-
 * inates between the surface and itself across thin sheets.
 *
 * rho is a COVERAGE/ANTI-MERGE knob, NOT a quality knob. A sweep on the
 * baseline cube (z04480_y03584_x02816, rho ∈ {0.85, 1.0, 1.5}) left mean-min-
 * angle (30.4 deg) and mean-edge (0.771 vox) BIT-IDENTICAL: triangle shape is
 * fixed by the point ARRANGEMENT (a cubic-lattice surface shell projected onto
 * tilted planes — anisotropic), which the ball cannot move. What rho does
 * change is the band edges: the voxel-derived spacing is ~0.77 vox, the safe
 * band is rho ≈ 1.3–2x that. Below ~1.1x (rho 0.85) sparse sheets fall through
 * — comp007 went genus 0 -> -18, 86 boundary loops. Above ~2x the empty ball
 * crowds (more cocircular pinhole intruders) for no quality gain. 1.2 vox
 * (~1.55x spacing) sits central in the band: clear of the fall-through floor,
 * with more anti-merge and seam-bridge headroom than the old 1.5 (~2x, top of
 * band). Per-cube quality is unchanged; downstream PinholeFill/HoleFill close
 * the boundary loops either way. */
#define BPA_RHO_VOX             1.2f

/* Step 0 — BPA wall-guard (anti-fusion). Ball-Pivoting at rho=1.2 with no
 * inter-wrap clearance can bridge two papyrus wraps that sit only ~2-3 vox apart,
 * fusing a stack of near-parallel sheets into ONE component (the downstream
 * stacked-wrap "monster"). A fusion bridge is a "wall" triangle: it stands nearly
 * PERPENDICULAR to the local surface (MLS) normal -- |dot(face_n, mean_vertex_n)|
 * ~ 0 -- and reaches across the gap with a LONG edge. A true surface triangle has
 * its face normal ~PARALLEL to the vertex normals (|dot| ~ 1) and short edges.
 * Reject a candidate that is BOTH steep (|dot| < COS) AND long (spanning edge >
 * MIN_EDGE); the long-edge conjunct spares sharp folds/rims (short edges) so this
 * fires only on through-thickness bridges. Distinct from the face-coherence guard
 * (which compares to a neighbour FACE and is fooled by a tilted neighbour on a
 * curved stack). Env: BPA_WALL_GUARD_COS / BPA_WALL_MIN_EDGE_VOX sweep,
 * BPA_NO_WALL_GUARD disables; disabled in the seam bridge (it legitimately spans
 * gaps). The downstream depth-peel splitter separates any stack this misses. */
#define BPA_WALL_GUARD_COS      0.34f   /* reject faces tilted > ~70 deg from the surface normal */
#define BPA_WALL_MIN_EDGE_VOX   2.0f    /* ...but only if the spanning edge is at least this long (vox) */

/* Step 0 — pre-BPA owned-region cloud trim (halo mode). The READ halo + LOP give
 * near-boundary owned verts full two-sided support (denoised, cross-cube-stable
 * positions), but we then drop POINTS within INSET voxels of every cube face
 * before triangulating, so BPA's open boundary lands strictly INSIDE the face.
 * Insetting (not the old PAD=0 split exactly at the shared plane) is what keeps
 * adjacent cubes' charts from TOUCHING: a wrap GRAZING the seam plane otherwise
 * lands in BOTH cubes' owned regions (interleaved samples a fraction of a voxel
 * apart) and doubles — a z-fighting seam. With the inset each cube ends INSET vox
 * short of the face, leaving a 2*INSET gap the cross-cube seam bridge spans. Keep
 * 2*INSET + the ~1-vox natural row gap below 2*bridge-rho_max (~4.8 vox) so the
 * bridge can still reach across. Applies to all 6 faces (the outer-grid faces
 * lose a negligible INSET-vox band of real surface). */
#define BPA_OWNED_TRIM_INSET    1.0f

/* Cut-at-plane trim (Mesh_trim_cut_to_owned_box, the halo-mode default when
 * inset > 0). Vertices/crossings within this of an owned-box plane are clamped
 * onto it: far above the double->float ulp at 128-vox coords (~1e-5, the CVT
 * boundary-site jitter that cost whole coarse rings under the drop-only rule),
 * far below any real feature. Max positional error = this. Also the minimum
 * output edge length the cut can create (crossings nearer an endpoint reuse
 * the endpoint). Env kill switch for the whole cut path: VES_TRIM_CUT=0. */
#define TRIM_CUT_SNAP_EPS_VOX   0.05f

/* Clip-at-box (halo mode, 2026-10-20).  1: the step-0 cloud reaches at least
 * TRIM_CLIP_CLOUD_REACH_VOX into the halo (a more negative --trim-inset reaches
 * further; the drivers' --trim-inset 0 and the BPA_OWNED_TRIM_INSET default
 * reach this far), so BPA's eroded open boundary lands past the cube face, and
 * the final trim cuts every chart at the EXACT cube box: adjacent cubes' charts
 * end on the same plane instead of ~1 rho short of it, 3-10 vox where the
 * cloud thins (PHerc0358 4x5x5: on-face boundary within 1 vox of the
 * neighbour's 58 -> 89%).  0 = the inset trims (BPA_OWNED_TRIM_INSET,
 * --trim-inset; cut-at-plane when the inset is positive, else drop-only).
 * Measured with halo 13 and MLS_PROJECT_RADIUS_VOX 8 (the reach is 0.75 R). */
#define TRIM_CLIP_AT_BOX           1
#define TRIM_CLIP_CLOUD_REACH_VOX  6.0f

/* Seam weld -- pre-bridge sliver cull. A boundary triangle whose open edge lies
 * in a seam plane is a bridge-front candidate; if it is a near-degenerate sliver
 * (min altitude = 2*area/longest-edge, in voxels, below this) the bridge primes
 * off a needle and emits holes / flipped-normal faces. Drop such triangles before
 * bridging (their other edges become fresh boundary); a post-bridge remesh can
 * refine later. Env override: SEAM_SLIVER_MIN_ALT. 0 disables. */
#define SEAM_SLIVER_MIN_ALT     0.3f

/* Cross-cube seam bridge (no eat-back). The bridge ball radius adapts to the
 * post-CVT boundary spacing: base = BRIDGE_RHO_K * median near-seam boundary-
 * edge length, clamped to [MIN, MAX], with the caller's SEAM_RHO as a floor.
 * The front escalates rho -> 1.5rho -> 2rho capped at MAX so sparse boundaries
 * still close, while 2*MAX stays below the inter-wrap clearance (NO inter-wrap
 * mergers). A bridge triangle whose longest edge exceeds 2*MAX is rejected.
 * Override at runtime with env SEAM_RHO (floor) / SEAM_RHO_MAX (cap). */
#define BRIDGE_RHO_MIN          1.5f
#define BRIDGE_RHO_MAX          3.0f
#define BRIDGE_RHO_K            0.75f

/* Cross-cube seam weld bridges the cubes' clean trimmed boundaries directly (no
 * peelback): the directed-glue BPA front rolls across the ~1-vox seam gap at an
 * escalating radius capped so 2*BRIDGE_RHO_MAX (=6 vox) < ~CUT_GAP_DEPTH (7 vox),
 * which guarantees NO inter-wrap mergers. An earlier ring-peel was removed --
 * peeling receded the boundary and starved the bridge, leaving MORE open seam on
 * real dense data. See src/remesh/seam_weld.c. */

/* Step 0 — Spatial-pairing cull. Replaces the directional dot-test cull
 * (backface_cull_per_vert) which intrinsically tears curved sheets at any
 * fixed sign-convention boundary. After LOP collapses MC's double envelope,
 * each front face has a co-located back face within ~residual-thickness.
 * Spatial pairing finds these pairs by centroid hash + opposite-normal
 * test and drops one of each pair by a deterministic position tie-break.
 * Halo-deterministic by construction; no global sign reference. */
#define PAIRING_RADIUS_VOX     3.0f /* max centroid distance to call a pair.
                                     * Must exceed post-LOP residual through-
                                     * thickness (~1-2 vox for ~5-vox layers
                                     * at R=12), but small enough that genuine
                                     * single-sided geometry doesn't pair.
                                     * Connected components THICKER than this
                                     * stay as closed double envelopes — that
                                     * is the correct behaviour for things
                                     * that genuinely aren't thin sheets. */
#define PAIRING_DOT_THRESHOLD -0.5f /* normals dot < this counts as opposite-
                                     * winding pair. -0.5 ≈ 120° tolerance,
                                     * loose enough for noisy MC normals on
                                     * curved sheets. */

/* Step 0 — exported halo width. The READ halo (--halo CLI arg) governs
 * how much neighbour data is loaded for MC + LOP; the EXPORT halo is the
 * narrower band that's actually written to per-cube OBJ. We export only
 * what grid_weld needs to find duplicate verts (1 vox is plenty given
 * grid_weld's 1e-4 vox hash precision and MC's half-vox positioning).
 * The wider read halo is still in effect for MC and LOP correctness. */
#define EXPORT_HALO_VOX          1

/* Step 1 */
#define ORACLE_UV_GRID_SIZE  320    /* UV grid resolution for raycasting */
#define ORACLE_MIN_GAP        10    /* voxel gap to count as sheet boundary */

/* Flatten -- scroll UV unwrap (depth + winding). See src/flatten/. */
#define FLATTEN_AXIAL_BINS        256   /* centerline slices along the scroll axis */
#define FLATTEN_CENTERLINE_SMOOTH   5   /* moving-average half-window over slice centers */
#define FLATTEN_PX_PER_VOX        1.0f  /* tifxyz cells per voxel, both axes. UVs are
                                         * length-like (vox), matching vc_obj2tifxyz's
                                         * metric mode (~1 cell per UV unit). */
#define FLATTEN_MAX_GRID_DIM     8192   /* cap on either tifxyz grid dimension */
#define FLATTEN_SPIRAL_MIN_PTS     64   /* min component verts to trust a spiral fit */

/* Flatten -- quadribbon pipeline (src/tools/quadribbon_pipeline.c) and the
 * solidify stage (src/flatten/quadribbon_solidify.c).  The fit lattice numbers
 * are the ones the 2026-09-01 4x5x5 champion (step11_peel) was produced with;
 * the pipeline must reproduce that certificate and fit byte-identically, so
 * they are constants, not config. */
#define QP_FIT_GRID_U        2.0    /* vox per lattice column (scroll_ribbon --grid-u) */
#define QP_FIT_SLICE_H       2.0    /* vox per lattice row / slice (--slice-h) */
#define QP_FIT_SAMPLE_H      2.0    /* chain sampling step (--sample-h) */
#define QP_FIT_ITERS         1      /* --iters */
#define QP_FIT_FINAL_ITERS   1      /* --final-iters */
#define QP_FIT_METRIC_ITERS  0      /* --metric-iters */
#define QP_FIT_PEEL_LAYERS   4      /* collision depth.  At 10x, 2/3/4 layers
                                     * gave exact primary+extras coverage of
                                     * 96.787/99.575/99.881%; four reaches the
                                     * accepted 4x coverage regime. */
#define QP_FIT_PROMOTE_PEEL_MIN_SHARE 0.005
    /* Collision-peel U runs this large relative to the primary fitted vertex
     * count are real missing sheet-scale coverage, not fragment debris.  Pack
     * them beside the primary atlas; retain smaller runs in *_extras. */
#define QP_FIT_PROMOTE_PEEL_MIN_VERTICES 8192
    /* The relative rule alone scales its cutoff with total block surface area
     * (about 9k vertices at 4x, but about 70k at 10x) and stranded 34 coherent
     * 10x runs / 960,780 recovered vertices in extras.  A physical-size OR
     * criterion keeps the cutoff stable across rungs; tiny runs remain extras. */
#define QP_VERDICT_CORE_RADIUS 64.0 /* ribbon_verdict --core-radius: the shipped
                                     * view excludes the umbilicus core */

/* Solidify: the solid ribbon is FITTED where there is an observation and
 * harmonic (cylindrical residual) where there is not; fills are CAPPED so a
 * large hole never becomes a chord through the adjacent wrap (the 10x marble
 * lesson).  Regime-bound: revalidate per rung. */
#define QS_GOOD_COLUMN_FRAC    0.04  /* a lattice column is GOOD when at least this
                                      * fraction of its rows is observed; the fill
                                      * domain is every row of every column between
                                      * the first and the last good column of a run
                                      * (the V domain is the box's z extent and every
                                      * wrap spans it -- user rule 2026-09-01) */
#define QS_FILL_MAX_U_GAP      64    /* a stretch of non-good columns between two
                                      * good ones wider than this stays empty */
#define QS_SKIP_DR_PITCH       1.5   /* across such a gap -- and across every row or
                                      * column bridge up to the gap reach -- the
                                      * radius extrapolated from each side's local
                                      * slope must land within this many pitches of
                                      * the other side, or the bridge is a wrap
                                      * skip and is refused */
#define QS_ORDER_TOL_FRAC      0.30  /* u is arc length, so a row bridge's angle
                                      * change must be its column span times the
                                      * run's median angle step per column, within
                                      * this fraction (ellipticity) plus
                                      * QS_ORDER_TOL_RAD; a bridge between fragments
                                      * placed out of angular order fails and is
                                      * refused at any length */
#define QS_ORDER_TOL_RAD       0.02
#define QS_SKIP_MIN_ROWS_FRAC  0.10  /* a gap between good columns must share at
                                      * least this fraction of the rows (>= 4) on
                                      * both sides to be verified; unverifiable
                                      * gaps are refused */
#define QS_RUN_MIN_OBSERVED    1024  /* a column run with fewer observed cells is
                                      * confetti the certificate could not place;
                                      * it is not emitted (counted, painted) */
#define QS_RUN_MIN_DENSITY     0.30  /* ... and so is a SMALL run (fewer than
                                      * QS_RUN_CONFETTI_MAX_OBS observed cells)
                                      * whose observed cells cover less than this
                                      * fraction of its rectangle over the rows it
                                      * occupies: 54-86 column slivers at 4-16%
                                      * baked as full-height black bars (user
                                      * review 2026-09-02).  Measured on the 10x3x3
                                      * tube: a density over ALL rows dropped real
                                      * 12-16k-cell arc fragments (coverage 99.1 ->
                                      * 88.3), hence the occupied-row density and
                                      * the size ceiling. */
#define QS_RUN_CONFETTI_MAX_OBS 8192  /* a run with this many observed cells is a
                                      * real fragment whatever its density */
#define QS_RUN_GAP_COLS        2     /* LAYOUT: emitted runs are placed consecutively
                                      * in u with this separator; the atlas gaps
                                      * between runs (unoccupied columns, confetti)
                                      * never reach the sheet.  Runs stay unbridged;
                                      * the original column range is in the report. */
#define QS_HOLE_VETO_FRAC      0.50  /* a hole (connected non-observed region inside
                                      * the fill domain) is refused AS A WHOLE when at
                                      * least this fraction of its cells is vetoed by
                                      * a bridge gate, and filled as a whole otherwise
                                      * (per-bridge vetoes drew comb teeth at hole
                                      * rims: alternating vetoed / filled rows) */
#define QS_HOLE_FUSION_FRAC    0.25  /* ... or when at least this fraction is vetoed
                                      * by a fusion-class gate (material, wrap-skip,
                                      * angular order): topology outranks cosmetics */
#define QS_RUN_MERGE_GAP_COLS  64    /* LAYOUT: a run spans unoccupied column gaps up
                                      * to this wide (= QS_FILL_MAX_U_GAP, the fill
                                      * rule then bridges them); measured 2026-09-02:
                                      * a single empty column split a run and drew a
                                      * black crack through a continuous fill (user
                                      * boxes 6, 7) */
#define QS_FOLD_STEP_FRAC      0.25  /* FOLD: an observed u-step shorter than this
                                      * fraction of du is compressed (the lattice
                                      * folded back; the bake smears) ... */
#define QS_FOLD_COLUMN_FRAC    0.50  /* (unused since the per-cell rule: the right
                                      * cell of a compressed pair is demoted to a
                                      * hole and re-interpolated; user box 1 had 29%
                                      * of its u-steps under 0.6 vox spread across
                                      * columns, so no column ever reached 50%) */
#define QS_DARK_CELL_SNAP_ENABLE 0   /* DARK observed cells (no CT ridge within the
                                      * bake's normal reach: rows that bake as black
                                      * dashes, user boxes 2/4/5).  MEASURED 2026-09-02:
                                      * moving them onto the ridge (<= 4 vox) cleared
                                      * dashes 19 -> 13 but cost DISTORTION 0.018 ->
                                      * 0.147% (4x5x5) and 0.36 -> 0.60% = a failed
                                      * gate (10x3x3): a row moved 3 vox against
                                      * unmoved neighbours is anisotropy by
                                      * definition.  The bake's normal reach carries
                                      * the fix instead (bake.normal_reach_vox); the
                                      * probe stays as the DARK gate. */
#define QS_DARK_U8             40    /* no papyrus at all along the normal (60 = the ridge
                                      * level demoted 22% of observed cells: dim papyrus is
                                      * still papyrus; dim rows are a display matter) */
#define QS_DARK_PROBE_REACH    4.0   /* the gate's probe = the bake's normal reach */
#define QS_DARK_SNAP_REACH     4.0
#define QS_MERGE_PHASE_AGREE   0.75  /* LAYOUT: a same-lineage column gap is bridged
                                      * only when the lifted phase is CONTINUOUS
                                      * across it (the angular-order test, local
                                      * radius) on at least this fraction of the
                                      * rows present on both sides; measured
                                      * 2026-09-02: a lineage-only merge bridged
                                      * runs whose phases jump by a turn and the
                                      * merged holes were refused and baked black */
#define QS_MIDLINE_REACH       6.0   /* MIDLINE test (user rule 2026-09-02: weight
                                      * darkness by the distance to the papyrus
                                      * midline, judged against the neighbours):
                                      * every observed cell probes the CT along its
                                      * lattice normal within this reach for the
                                      * ridge (the midline) ... */
#define QS_MIDLINE_WINDOW      4     /* ... the median ridge offset over the
                                      * (2w+1)^2 observed neighbours is the local
                                      * reference (a systematic face offset is not
                                      * an error) ... */
#define QS_MIDLINE_OUTLIER_VOX 2.0   /* ... a cell is SUSPECT when it bakes DARK (no
                                      * CT >= QS_DARK_U8 within +-1 vox) AND the
                                      * nearest papyrus face along its normal (first
                                      * sample >= QS_FILL_SNAP_MIN_U8) is further
                                      * than this, or when no face is within reach:
                                      * darkness weighted by the distance to the
                                      * papyrus (user rule).  Suspects are demoted
                                      * and refit through their neighbours.  A first
                                      * version compared the ridge MAXIMUM offset
                                      * with the neighbours' median and flagged 33%
                                      * of the sheet: the maximum flips between the
                                      * two bright faces (p50 offset 3 vox). */
#define QS_MIDLINE_ISOLATED_MAX 3    /* a suspect is REFIT (demoted, interpolated from
                                      * its neighbours) only when at most this many of
                                      * its 8 neighbours are suspects too: a dash or a
                                      * stray row.  Dense suspect regions are the
                                      * fit's systematic depth error (measured
                                      * 2026-09-02: 20% of observed cells sit dark
                                      * and > 2 vox from papyrus; demoting them all
                                      * shattered coherence 96 -> 78%): reported,
                                      * left in place, owned by the shell-dedup
                                      * campaign */
#define QS_DARK_DEMOTE         0     /* MEASURED 2026-09-02: refitting even the ISOLATED
                                      * midline suspects through their neighbours raised
                                      * depth seams 0.31 -> 1.57% (4x5x5) and 0.64 -> 2.83%
                                      * (10x3x3) with more dashes, because the neighbours
                                      * themselves sit ~3 vox off the papyrus (dense suspects
                                      * 17%): the MIDLINE test stays a GATE + report, the
                                      * refit is off until the fit's depth error is fixed
                                      * upstream.  1 = refit isolated suspects. */
#define QS_DARK_DEMOTE_DOC     1     /* an observed cell with no CT ridge within
                                      * QS_DARK_PROBE_REACH along its normal (it
                                      * would bake as a black dash) is demoted to a
                                      * hole and interpolated from its neighbours,
                                      * which do sit on papyrus; provenance FILL */
/* --- RIDGE TRACK (src/flatten/ridge_track.c): put the ribbon ON the papyrus ---
 * MEASURED 2026-09-03: the source mesh itself sits p50 2.5 vox from the brightest
 * papyrus within 4 vox of it (63% of its vertices read >= 70), and the solid ribbon
 * inherits that.  The reach is kept at or under the verdict's COVERAGE radius (3.0
 * vox) so a tracked cell stays within it of the mesh it came from.
 * (python/scripts/ribbon_wrap_tracker.py): the solid ribbon
 * sits p50 3-6 vox from the nearest CT wrap ridge, in a stack whose local ridge
 * spacing is 15-17 vox, and 0% of the samples were FUSED (every one had a dark
 * gap either side).  So the surface runs on a wrap's shoulder or in the gap and
 * drifts onto the next wrap over a run -- the reviewer's swirl.  The tracker
 * chooses a per-cell offset along the cell normal that lands on a ridge, stays
 * near the fit, and varies smoothly over the lattice (so neighbours pick the
 * SAME ridge).  An independent per-cell snap was measured worse in 2026-09-02
 * (`QS_FILL_SNAP_ENABLE`); the smoothness term is the difference. */
#define QS_RIDGE_SNAP_ENABLE   1     /* PROMOTED 2026-09-03 after a measured A/B on both
                                      * rungs, same fit, same exe.  It puts the ribbon ON
                                      * the papyrus and is GATE-NEUTRAL:
                                      *   4x5x5   on-papyrus 57.2 -> 81.9%, CT at the cell
                                      *           p50 92 -> 128; verdict 1/8 both ways;
                                      *           coverage 90.5 -> 90.3, coherence 96.2 both
                                      *   10x3x3  on-papyrus 46.3 -> 65.7%, CT 53 -> 83;
                                      *           verdict 1/8 both ways; coverage 99.2 ->
                                      *           99.1, distortion 0.436 -> 0.407
                                      * The only cost is TEXTURE/depth-seams (0.35 -> 0.48%
                                      * and 0.66 -> 0.82%), the gate that already failed.
                                      * By eye the 1:1 bake crops of the reviewer's boxes
                                      * are brighter and sharper (ridge_ab_final.png).
                                      * Evidence: output/pherc0139_*_ridge_final_20260903. */
#define QS_RIDGE_EDGE_LIMIT    5.7   /* no displaced lattice edge may exceed this (the
                                      * verdict's TANGLE/long-edges gate is 6.0 and
                                      * tolerates none).  Offsets on a violating edge
                                      * are shrunk until it fits. */
#define QS_RIDGE_REACH         2.5   /* half-width of the offset search, vox: under
                                      * half the measured 15-17 vox ridge spacing,
                                      * so a cell cannot reach the next wrap */
#define QS_RIDGE_STEP          0.25  /* offset discretisation.  With MAX_STEP 1 this is also
                                      * the largest offset difference between neighbours, so
                                      * it sets how much depth step the tracker can add: at
                                      * 0.5 it cost TEXTURE/depth-seams 0.35 -> 0.48%. */
#define QS_RIDGE_PRIOR         0.030 /* cost per vox of |offset| (stay near the fit) */
#define QS_RIDGE_SMOOTH_U      0.250 /* cost per vox of offset change along u.  At 0.060
                                      * (measured 2026-09-03) neighbours chose ridges up to
                                      * 12 vox apart: on-papyrus rose 37 -> 74% but the
                                      * verdict went 1 -> 4 failed gates (TANGLE/long-edges,
                                      * TANGLE/cross-wrap).  The data term spans [0,1], so a
                                      * weight of 0.25/vox makes a 4-vox disagreement cost
                                      * more than any data gain. */
#define QS_RIDGE_SMOOTH_V      0.250 /* ... and across v */
#define QS_RIDGE_MIN_U8        70.0  /* CT value that counts as papyrus */
#define QS_RIDGE_PROFILE_WIN   0     /* cells (odd; 0 or 1 = off) over which a cell's CT
                                      * profile is AVERAGED before the tracker chooses its
                                      * offset.  MEASURED 2026-09-03: the brightest voxel
                                      * along a normal flips between a wrap's two fibre
                                      * layers from cell to cell, so the per-cell ridge
                                      * field steps over 0.75 vox on 31-35% of neighbour
                                      * pairs while the mesh does so on 0.24-0.34% -- the
                                      * CT ridge is ~100x rougher than the surface it is
                                      * meant to define.  Averaging the profile over a few
                                      * cells first gives a ridge that is a SURFACE fitted
                                      * to a neighbourhood rather than a per-cell maximum,
                                      * so the tracker can follow the papyrus without
                                      * fighting the smoothness terms.
                                      * MEASURED 2026-09-03 and NEUTRAL: windows 5 and 11
                                      * give seams 0.188% and 0.190% against 0.189% with
                                      * none.  The row DP's own L1 smoothness already
                                      * picks a coherent path through the flicker, so
                                      * pre-averaging the profile changes nothing.  Left
                                      * off; the finding it came from (the CT ridge is
                                      * ~100x rougher than the mesh) still stands and is
                                      * why re-meshing is NOT the lever. */
#define QS_RIDGE_FLATTEN       0.05  /* FLATTEN term: cost per voxel of the cell's depth
                                      * DEVIATION FROM ITS NEIGHBOURHOOD, measured exactly
                                      * as the verdict's TEXTURE/depth-seams gate measures
                                      * it -- radius minus a 9-cell local median.  That
                                      * gate exists ("BORN FAILING by design") to be driven
                                      * down by a claim-depth fix: blocks of cells sitting
                                      * 1-2 vox proud of their neighbours because the claim
                                      * DP hopped between the front and back face of the
                                      * prediction shell.  With this term the tracker
                                      * chooses, among the offsets that keep a cell on
                                      * papyrus, the one that also puts it level with its
                                      * neighbourhood -- so it repairs the plateaus instead
                                      * of inheriting them.  0 disables.
                                      * SWEPT 2026-09-03 on the 4x5x5 (depth-seams /
                                      * on-papyrus): 0 -> 0.400% / 79.8%, 0.05 -> 0.368% /
                                      * 75.5%, 0.15 -> 0.341% / 64.8%, 0.30 -> 0.336% /
                                      * 60.0%, 0.60 -> 0.333% / 58.1%; the champion without
                                      * the tracker is 0.348% / 57.2%.  Seams asymptote at
                                      * 0.333% -- the gate wants 0.100%, so the rest is the
                                      * FIT's claim-depth, not reachable from this stage.
                                      * 0.05 keeps the texture win at champion-level seams.
                                      * Relaxing QS_RIDGE_MAX_STEP to 2/6/10 does NOT help
                                      * (0.350 / 0.359 / 0.362): the smoothness weight, not
                                      * the bound, is what holds a plateau together. */
#define QS_RIDGE_FLATTEN_WIN   9     /* local median window, cells (matches the gate) */
#define QS_RIDGE_ITERS         3     /* row DP rounds (round 2 on sees the v pull) */
#define QS_RIDGE_MAX_STEP      1     /* HARD bound: adjacent cells' offsets may differ by
                                      * at most this many QS_RIDGE_STEPs.  An unbounded L1
                                      * smoothness (measured 2026-09-03, even at 0.25/vox)
                                      * still let two neighbours pick offsets 8 vox apart
                                      * where the data was emphatic, which broke
                                      * TANGLE/long-edges and TANGLE/cross-wrap.  With this
                                      * bound an emitted edge can grow by at most
                                      * 2 * STEP * MAX_STEP voxels, so the tangle gates are
                                      * safe by construction, and the field can still drift
                                      * a whole wrap over 20 cells. */

#define QS_RIDGE_FILL_REACH    6.0   /* DARK FILLS ARE RECOVERABLE (user, 2026-09-08): a fill
                                      * cell has no observation to stay near, so its search
                                      * half-width along the normal is this, not QS_RIDGE_REACH.
                                      * Under half the 9.5-17 vox layer gap so a fill cannot reach
                                      * the next wrap; the row DP's MAX_STEP bound (0.25 vox per
                                      * cell) still makes the move coherent: a fill 14 cells from
                                      * its rim can move the full width, the rim itself cannot.
                                      * MEASURED 2026-09-08 (same fit, same exe, reach 2.5 -> 6):
                                      *   assembled F0 4x5x5 ribbon: fills on papyrus 39.2 ->
                                      *   48.8%, dark bake fills 68.6k -> 67.0k of 488k, seams
                                      *   0.166 -> 0.169%, coverage 89.5 both, tangle gates hold
                                      *   (max edge 6.00);
                                      *   champion F0 fit ribbon: fills 36.2 -> 43.4%, seams
                                      *   0.438 -> 0.449%, coverage 98.9 both.
                                      * Of the dark fills 70% have no source vertex within 10
                                      * vox (a hole in the prediction, not a missed recto):
                                      * those are not recoverable by any local search.
                                      * Evidence: output/assemble_f0_4x5x5_20260907/solid_fillreach,
                                      * output/quadribbon_f0_4x5x5_20260908/stage4_solid{,_prefillreach}. */
#define QS_RIDGE_FILL_PRIOR    0.0   /* fills pay no cost for |offset| (observed cells: QS_RIDGE_PRIOR) */

/* --- EXACT LOCAL FRAME -------------------------------------------------------
 * The lane slices at z = const and measures radius in that plane.  MEASURED
 * 2026-09-03 (python/scripts/axis_frame_compare.py): the papyrus is
 * perpendicular to the LOCAL AXIS TANGENT, not to +Z -- area-weighted
 * |cos(mesh normal, tangent)| 0.121 on the 10x3x3 and 0.123 on the 4x5x5,
 * against |cos(normal, +Z)| 0.201 and 0.181; the local frame is the better wrap
 * frame over 76-79% of mesh area.  A z-plane therefore cuts a tilted wrap in an
 * ellipse and its apparent radius is wrong by r*(1/cos t - 1): measured
 * |r_plane - r_perp| p90 6.1 vox on the 4x5x5 and 15.8 vox on the 10x3x3
 * (1.66 pitches, where wraps are 9.5 apart).  Straightening does NOT fix this --
 * it removes the translation, not the tilt.
 * With this armed the solid stage measures radius PERPENDICULAR to the local
 * tangent, so the wrap-skip, radial-order, core and RAMP tests all see the
 * true radius.  Needs the axis curve (geometry.axis_table); no-op without it. */
#define QS_COLUMN_JUMP_PITCH   1.0   /* COLUMN-CONTINUITY repair: a lattice column is one
                                      * angular position (MEASURED 2026-09-03: a column
                                      * holds its angle to p50 0.000 and p90 0.017 vox of
                                      * arc per vox of z), so its radius must vary
                                      * smoothly down the rows.  A cell whose radius
                                      * differs from its column's local median by more
                                      * than this many pitches is ON ANOTHER WRAP -- the
                                      * certificate's lift changed between adjacent z --
                                      * and is demoted so the fill bridges its rows
                                      * instead.  This is what refuses 284,773 row
                                      * neighbours on the 10x10x10 (they sit at the same
                                      * angle, 2 vox apart in z, 27 vox apart in radius)
                                      * and shatters its largest run into 34,908
                                      * components.  0 disables. */
#define QS_COLUMN_JUMP_WIN     15    /* rows in that local median (odd) */
#define QS_COLUMN_RELOCATE     0     /* instead of DEMOTING a wrong-wrap cell, move it
                                      * radially onto its column's local median -- the
                                      * radius its neighbours agree on.  Demoting costs
                                      * coverage (the cell stops representing its source
                                      * vertex: 75.7% -> 72.7% on the 10x), and the peel
                                      * band cannot give the coverage back (measured: only
                                      * 0.5% of demoted cells have a correct-wrap twin
                                      * there).  But the correct-wrap MATERIAL is present
                                      * -- the wraps are separated, measured 0% fused -- so
                                      * a cell moved to the column median lands near real
                                      * material of the right wrap and may keep the
                                      * coverage that demotion loses.  0 = demote.
                                      * MEASURED 2026-09-03 and NOT EFFECTIVE AS WRITTEN:
                                      * it writes `field[]`, but the build reads observed
                                      * positions through `sel[]` into the input mesh, so
                                      * the cell does not actually move.  The 10x run with
                                      * it on reads coverage 75.8%, 34,967 components,
                                      * seams 2.902% -- the same as NO repair (34,908
                                      * components), which is the tell.  Relocating for
                                      * real needs an override array for observed
                                      * positions, and it is worth questioning first:
                                      * placing a cell at a computed radius INVENTS an
                                      * observation, which is what the fill already does
                                      * honestly after a demotion. */
#define QS_OBS_SMOOTH_VOX      0.0   /* DEPTH SMOOTHING of the emitted lattice: bounded
                                      * Jacobi smoothing of the per-cell radius, no cell
                                      * moving more than this many voxels in total.
                                      * MEASURED 2026-09-03: after the ridge tracker, the
                                      * column repair and the row-trend smoothing, 84-89%
                                      * of the remaining depth seams join TWO REAL
                                      * OBSERVATIONS -- the extracted surface's own
                                      * roughness at the 2-cell scale, which is exactly
                                      * what the gate's 9-cell high-pass measures.  The
                                      * ridge tracker cannot remove it because its CT term
                                      * defends every local ridge; a small unconditional
                                      * smoothing can, and a bound well inside the
                                      * verdict's 3 vox COVERAGE radius keeps every cell
                                      * on its source vertex.  0 disables.
                                      * MEASURED 2026-09-03 and REJECTED: bounds 0.30 and
                                      * 0.75 vox give seams 0.278% and 0.829% against
                                      * 0.189% with no smoothing, and the verdict goes
                                      * 1/8 -> 2/8.  The BOUND is the problem: a cell that
                                      * wants to move further is clamped, and the clamp
                                      * boundary is a new step.  That is the third repair
                                      * to fail this way (fill cap, depth-outlier
                                      * demotion, this) -- every threshold-based repair
                                      * creates steps at its own threshold.  What works is
                                      * continuous: the ridge tracker's flatten term and
                                      * the row-trend median. */
#define QS_OBS_SMOOTH_ITERS    8     /* Jacobi passes */
#define QS_OBS_SMOOTH_LAMBDA   0.5   /* per-pass step toward the neighbour mean */
#define QS_ROW_TREND_SMOOTH    17     /* rows in a median smoothing of the fill's per-row RADIUS
                                      * baseline (odd; 0 or 1 = off).  That baseline is the
                                      * median radius of each row's own observations, so two
                                      * adjacent rows observing different columns can differ by
                                      * more than the seam gate's 0.75 vox, and the fills that
                                      * ride on it inherit the jump.  MEASURED 2026-09-03 on the
                                      * 4x5x5: fill-fill pairs carry 29% of the depth seams
                                      * along v (3,707 of 12,724) even though a harmonic solve
                                      * should be smooth.  A wrap's radius varies smoothly with
                                      * z, so the baseline may be smoothed; the harmonic
                                      * residual still reproduces the observations exactly at
                                      * the cells that have them. */
#define QS_COLUMN_JUMP_2D      1     /* also test across COLUMNS (a separable median down the
                                      * rows and then along the columns).  A wrong-wrap cell is
                                      * a pitch off its neighbourhood in BOTH directions; the
                                      * column-only test catches it only where the column has
                                      * enough rows.  0 = column only. */

#define QS_ARCLEN_V            1     /* the SHEET's v is arc length along the umbilicus rather
                                      * than world z.  The lattice rows are perpendicular to the
                                      * local axis, so a v-edge spans sqrt(1+slope^2) voxels of
                                      * surface per voxel of z: MEASURED 2026-09-03, the ribbon's
                                      * v-edge stretch tracks that band for band (1.0123 at slope
                                      * < 0.15 up to 1.0674 at 0.35-0.45), so one sheet is
                                      * stretched 1% at its upright end and 7% at its steepest --
                                      * a 5.5-point differential that NO gate sees, because none
                                      * measures v scale.  Arc length is a function of z alone,
                                      * so this is a 1-D monotone remap of the row coordinate,
                                      * applied ONLY where the sheet is composited
                                      * (`quadribbon_strips --axis-table`): the lattice, the
                                      * verdict and every sidecar keep v = z. */
#define QS_PERP_RADIUS         1     /* measure radius perpendicular to the axis tangent */

#define QS_DEPTH_OUTLIER_VOX   0.0   /* DEPTH-OUTLIER demotion: an observed cell whose
                                      * radius differs from its 9-cell local median by
                                      * more than this is demoted to a hole, so the
                                      * harmonic fill replaces it with the surface
                                      * through its neighbours.  This is the same
                                      * high-pass the verdict's TEXTURE/depth-seams gate
                                      * uses, applied as a repair instead of a report:
                                      * a block of cells the claim DP put a voxel or two
                                      * proud of its surroundings (the front/back faces
                                      * of the prediction shell) becomes fill and the
                                      * plateau goes away.  0 disables.
                                      * MEASURED 2026-09-03 and REJECTED: thresholds 0.75
                                      * and 0.50 vox give depth-seams 0.464% and 0.484%
                                      * against 0.368% with no demotion.  Replacing an
                                      * outlier with fill does not remove the step, it
                                      * moves it to the patch BOUNDARY, and the demoted
                                      * cells shrink the edge count they are measured
                                      * against.  The repair has to pick a different
                                      * CLAIM, not delete the cell. */
#define QS_DEPTH_OUTLIER_WIN   9     /* its local median window, cells */
#define QS_GATE_RAMP_PITCHES   3.0   /* RAMP gate: within one run, u is arc length
                                      * and the phase is the geometric angle, so
                                      * the ribbon must gain ONE pitch of radius
                                      * per turn.  A run that gains more than this
                                      * many pitches per turn is walking ACROSS the
                                      * wrap stack -- the reviewer sees it as a
                                      * swirl / smear.  Measured 2026-09-03 on the
                                      * 10x3x3 tube: the big material islands gain
                                      * 1.0-1.5 pitches per turn (correct), while
                                      * seven islands at r 235-475 gain 19-49
                                      * (they follow mesh where the prediction has
                                      * FUSED the wraps: the source radius
                                      * histogram there is solid, comb period 4 vox
                                      * instead of 9.5). */
#define QS_GATE_RAMP_MAX       0.10  /* ... and at most this fraction of observed
                                      * cells may sit in such runs */
#define QS_RAMP_MIN_TURNS      0.15  /* a run must span at least this many turns
                                      * before its ramp is measured.  Below that
                                      * the least-squares slope is noise (measured
                                      * 2026-09-03: runs under 0.15 turns report
                                      * 33-117 pitches/turn on BOTH rungs), and the
                                      * ramp is confounded by the wraps' own
                                      * non-circularity -- PHerc0139's wraps deviate
                                      * by ~10% of r, which at r 450 is 4.7 pitches
                                      * over a third of a turn.  RAMP is therefore a
                                      * SCREEN: a flagged run is confirmed by the
                                      * source-mesh radius comb (fused wraps show a
                                      * solid histogram, period 4 vox instead of the
                                      * 9.5 pitch) and by a cross-section. */
#define QS_GATE_SCALE_LOG2     0.4   /* SCALE gate: a lattice triangle whose 3-D
                                      * area differs from its (u,v) area by more
                                      * than this many octaves (0.4 = 1.32x) is
                                      * SMEARED: the bake reads a stretched or
                                      * crumpled patch of CT into one pixel.
                                      * The verdict's DISTORTION gate measures
                                      * anisotropy (sigma1/sigma2) and is BLIND to
                                      * uniform scale, which is why the reviewer's
                                      * 2026-09-03 smear boxes passed it.
                                      * Measured on the reviewer's boxes: inside
                                      * p90 1.7, outside p90 1.18; observed cells
                                      * p90 0.27-0.29 on both rungs. */
#define QS_GATE_SCALE_MAX      0.08  /* ... and at most this fraction of emitted
                                      * triangles may exceed it (4x5x5 measured
                                      * 4.5%, 10x3x3 tube ~15%) */
#define QS_FILL_SUPPORT_CELLS  64    /* FILL-SUPPORT gate: a fill cell this many
                                      * lattice steps from the nearest observation
                                      * is unsupported invention.  Measured
                                      * 2026-09-03: 4x5x5 fills p50 35 p90 126,
                                      * 10x3x3 tube p50 66 p90 297 max 642 (a
                                      * column with QS_GOOD_COLUMN_FRAC of its
                                      * rows observed is filled over EVERY row).
                                      * Reported, not capped: the cap is a
                                      * separate measured decision. */
#define QS_FILL_MAX_DIST_CELLS 0     /* CAP: a fill cell further than this many
                                      * lattice steps from the nearest observation
                                      * is not emitted (0 = no cap, today's
                                      * behaviour).  The fill domain rule fills
                                      * every row of a GOOD column, and a column is
                                      * good at QS_GOOD_COLUMN_FRAC (4%) of its
                                      * rows, so a column observed over 26 of 639
                                      * rows is invented over the other 613.  Those
                                      * cells land on papyrus as often as the
                                      * observations do (measured), but they carry
                                      * 91% of the SCALE violations on the 10x3x3.
                                      * MEASURED 2026-09-03 at 64 and REJECTED:
                                      * 4x5x5 fills 420,680 -> 297,453 (-29%) with
                                      * SCALE 2.47% -> 2.52% (no better); 10x3x3
                                      * fills 2,097,910 -> 1,049,948 (-50%) with
                                      * SCALE 9.89% -> 8.33% (still FAIL) -- the
                                      * scale violations are NOT concentrated in the
                                      * far fills, so the cap only trades marbling
                                      * for black.  The reviewer said the same by
                                      * eye. Evidence: output/pherc0139_*_fillcap64_20260903. */
#define QS_GATE_FILL_FAR_MAX   0.35  /* ... and at most this fraction of fill cells
                                      * may be further than that */
#define QS_GATE_FOLD_MAX       0.01  /* solid gates (fractions of observed cells /
                                      * of hole cells): fold-demoted, dark and not
                                      * recovered, refused hole area */
#define QS_GATE_DARK_MAX       0.05  /* MIDLINE gate: fraction of observed cells that are
                                      * ISOLATED suspects (dashes; measured 2.9% on the
                                      * 4x5x5, 3.7% on the 10x3x3 -- they are refit);
                                      * the dense suspect fraction is reported, not gated */
#define QS_GATE_REFUSED_HOLE_MAX 0.20  /* measured 12-18% on the accepted state */
#define QS_FILL_SNAP_ENABLE    0     /* MEASURED 2026-09-02 on the 4x5x5 + 10x3x3
                                      * (smooth axis, layout): the snap moved 97% of
                                      * fills by p50 1.0 vox but the wide black fill
                                      * bands stayed black (CT max along the normal
                                      * ~59 within 6 vox: dim or absent papyrus) and
                                      * depth seams rose 0.37 -> 1.69% / 0.56 -> 5.5%;
                                      * no visible gain -> OFF (champion rule). 1
                                      * re-arms it for an A/B. */
#define QS_FILL_SNAP_REACH     6.0   /* CT-RIDGE SNAP of FILL cells (measured
                                      * 2026-09-02: fills baked black lay 2-6 vox off
                                      * the papyrus with bright CT within reach along
                                      * the lattice normal for 61-90% of them): a fill
                                      * moves along its normal to the NEAREST voxel
                                      * at or above QS_FILL_SNAP_MIN_U8 within this
                                      * reach (the neighbouring wrap's face is >= 8
                                      * vox away), refined to the local ridge maximum
                                      * within QS_FILL_SNAP_RIDGE_HALF; observed cells
                                      * never move */
#define QS_FILL_SNAP_MIN_U8    60
#define QS_FILL_SNAP_RIDGE_HALF 1.5
#define QS_FILL_SNAP_SMOOTH_ITERS 3  /* Jacobi passes on the snap displacement over
                                      * fill cells (observed neighbours pin 0) */
#define QS_WRAP_GATE_VOX       6.0   /* mirrors RIB_WRAP_GATE (ribbon.c) and
                                      * RV_WRAP_GATE (ribbon_verdict.c): no emitted
                                      * edge may span the inter-wrap gap.  ribbon.c
                                      * is not linkable into the pipeline. */
#define QS_CORE_RADIUS_VOX     64.0  /* no fill inside the umbilicus core */
#define QS_BRIDGE_MAX_CELLS    8     /* a row bridge between two observations at
                                      * most this many cells apart is checked against
                                      * the fit's chord gates (RIB_UFILL_MAX reach) */
#define QS_FILL_STRETCH        1.25  /* ... its rim-to-rim chord must be at most this
                                      * times the lattice arclength it replaces
                                      * (RIB_FILL_STRETCH): a chord to the adjacent
                                      * wrap fails it and VETOES the row's cells */
#define QS_FILL_CHORD_ABS      24.0  /* ... and at most this long in voxels
                                      * (RIB_FILL_CHORD_ABS) */
#define QS_BBOX_MARGIN_VOX     32.0  /* a fill may extend this far beyond the input
                                      * ribbon's bounding box: the RAW is read
                                      * anywhere and the fit ribbon stops short of
                                      * the mesh box faces (6 vox refused 70,912
                                      * bridged-gap fills on the 4x5x5, 2026-09-02) */
#define QS_BAND1_ADOPT_DR_PITCH 0.35 /* a peel-band observation is the SAME wrap as
                                      * its band-0 neighbourhood when its radius is
                                      * within this many pitches (same-sheet wobble
                                      * stays <= 0.3 turn; a ply sits >= 0.5) */
#define QS_BAND1_NEIGHBOUR_CELLS 8   /* search window (cells) for that band-0
                                      * reference radius */
#define QS_LATTICE_EPS         1e-3  /* |u/du - round| tolerance when recovering
                                      * the lattice from UV */
#define QS_PHASE_MISMATCH_MAX  1.5707963 /* sidecar-vs-atan2 lifted-phase mismatch
                                      * above which an observation is reported as
                                      * phase-inconsistent (pi/2) */
#define QS_OPTIMIZE_ROUNDS     2     /* untangle -> refit rounds in stage 5 */
#define QS_OPTIMIZE_MIN_GAIN   0.05  /* stop when long conflicts drop by less */
#define QS_REPARAM_FINAL       0     /* 1 = scroll_ribbon --preserve-input-topology
                                      * on the optimized ribbon (metric re-solve;
                                      * the installed certificate gauge is retained
                                      * by default -- measured lever) */

/* Step 1c -- Developability cut (Stein/Grinspun/Crane 2018, sec 4.4). The FIRST
 * splitter: compute per-vertex Crane energy lambda_v = lambda_min(A_v) on the raw
 * BPA mesh (no optimization), mark seam vertices (lambda > EPS), remove the seam
 * band (+ geometric dilation) and keep the connected pieces -- a cut THROUGH the
 * non-developable ridge, i.e. exactly where the papyrus stops being one
 * developable sheet. A clean wrap has no spanning seam, so nothing disconnects
 * (self-gates: NO intra-sheet split). The piece set is accepted only if it is
 * measurably MORE developable than the parent (lambda-energy gate); else the
 * component falls through to bridge-cut/overlap unchanged. All env-overridable
 * (read in pipeline_cube.c) so they sweep without a rebuild; calibrate EPS on a
 * known merged-wrap vs clean cube. See src/split/dev_cut.c. */
#define DEV_CUT_EPS            0.05  /* lambda_min above which an interior vertex is
                                      * a seam (rad-weighted, scale/tessellation-
                                      * invariant). PROVISIONAL -- calibrate in the
                                      * bimodal gap between body and seam. Env:
                                      * DEV_CUT_EPS. */
#define DEV_CUT_GAP_DEPTH     3.5f   /* exclusion zone around seam verts (voxels),
                                      * half of CUT_GAP_DEPTH so the dev-cut barrier
                                      * is narrower than the bridge cut. Env:
                                      * DEV_CUT_GAP_DEPTH. */
#define DEV_CUT_MIN_COMP_VERTS 200   /* a survivor piece needs >= this many verts to
                                      * count as a real sheet (== RESPLIT_MIN_COMP_
                                      * VERTS). Smaller crumbs are ignored. */
#define DEV_CUT_GATE_MARGIN   0.02   /* accept the split only if every piece's
                                      * non-developable interior fraction is at
                                      * least this much BELOW the parent's. Env:
                                      * DEV_CUT_GATE_MARGIN. */
#define DEV_CUT_GATE_ABS_CEIL 0.05   /* ...AND below this absolute fraction, so a
                                      * still-tangled "piece" can't be accepted just
                                      * because it is marginally better than a very
                                      * bad parent. Env: DEV_CUT_GATE_ABS_CEIL. */

/* Step 1b-peel — stacked-wrap separator (src/split/depth_peel.c). BPA (rho=1.2,
 * no inter-wrap clearance) can fuse papyrus wraps ~2-3 vox apart into ONE
 * component; depth_peel projects verts onto the component PCA normal and cuts mesh
 * edges whose endpoints JUMP in depth by more than MIN_GAP -- the inter-wrap bridge
 * edges -- then returns the connected layers. A single sheet (however folded) has
 * only short edges, so no large jump: it self-gates to one piece (the "NO
 * intra-sheet split" guarantee). Runs ahead of dev-cut/bridge/overlap; whatever it
 * can't cleanly separate (a strongly curved stack) falls through to overlap-sep.
 * Env: DEPTH_PEEL_MIN_GAP_VOX / DEPTH_PEEL_GAP_DEPTH; VES_DEPTHPEEL_OFF disables. */
#define DEPTH_PEEL_MIN_GAP_VOX  1.5  /* depth jump (vox) across a triangle edge that
                                      * marks an inter-wrap bridge: above the intra-
                                      * sheet edge length (~0.6-1.0 vox), below the
                                      * 2-3 vox inter-wrap spacing. THE key knob;
                                      * calibrate on a stacked vs a clean cube. */
#define DEPTH_PEEL_GAP_DEPTH    1.0f /* exclusion zone (vox) dilated around the cut
                                      * (KD-tree, like CUT_GAP_DEPTH) so a slightly
                                      * ragged bridge band still severs cleanly.
                                      * Env: DEPTH_PEEL_GAP_DEPTH. */
#define DEPTH_PEEL_MIN_COMP_VERTS 200 /* a peeled layer needs >= this many verts to be
                                      * kept: a fold flap is small and dropped, a real
                                      * wrap is large (== RESPLIT_MIN_COMP_VERTS). */

/* Step 2 */
#define SEED_RING             20    /* BFS expansion hops for source/sink */
#define MAX_FLOW_LIMIT       100    /* Edmonds-Karp early exit */
#define CUT_GAP_DEPTH       7.0f   /* exclusion zone around cut (voxels) */
#define BRIDGE_MAX_DEPTH      10    /* max recursion depth */
#define FLOW_INF       (1 << 30)   /* ~1 billion - never INT_MAX */

/* Short-handle sever (post hole-fill). BPA can roll a thin self-bridge that
 * fuses a sheet into a genus>0 tangle (seen on ~4/100 4x5x5 cubes, up to
 * genus 10, every loop < 35 vox). Open every non-separating loop shorter than
 * this (the thin bridges) and keep longer ones -- a per-cube sheet patch has no
 * legitimate scroll-scale handle, but the length bound is a safety margin. Set
 * env VES_SEVER_OFF=1 to disable (for A/B). */
#define SEVER_MAX_LOOP_VOX   60.0   /* double: max handle-loop length to sever */

/* Step 3 — Overlap separator */
#define MIN_FRAGMENT_VERTS_S3   30     /* percent threshold for small-comp merge */
#define OVERLAP_GRID_SCALE       2.0    /* cell_size = scale * sqrt(median_tri_area) */
#define OVERLAP_NEG_WEIGHT       1e6    /* negative weight multiplier for overlaps */
#define OVERLAP_MIN_FACES        50     /* minimum faces to attempt separation */
#define OVERLAP_EDGE_EPS         1e-6   /* epsilon for 2D intersection tests (double) */

/* Step 5 — Cotangent Laplacian constants */
#define COT_WEIGHT_MIN          1e-8f  /* minimum cotangent weight (clamp) */
#define COT_SIN_GUARD           1e-12f /* guard for degenerate triangles */

/* Snap-back CG solver */
#define SNAP_CG_TOL          1e-6   /* relative residual tolerance */

/* Step 6 */
#define MIN_BARY_SUBDIV        6   /* minimum barycentric samples per edge */

/* Step 0 — CVT/RVD variational remesher. The CWF energy converges
 * by ~12-15 iterations with the decaying lambda_CVT, well short of the standalone
 * default of 50; the pipeline trades the tail for throughput. */
#define CVT_PIPELINE_ITERS          12    /* Lloyd/CWF iterations per component       */
#define CVT_WIND_TOL_DEFAULT      0.30    /* max branch-free turn span on any edge     */
#define CVT_TARGET_SPACING_PITCH  0.44    /* initial uniform edge spacing / wrap pitch */
#define CVT_WIND_MAX_RETRIES         4    /* winding shortcut: density may cure it     */
#define CVT_TOPOLOGY_MAX_RETRIES     3    /* 2x attempts on topology failure, then retain source chart */
/* Mid-Lloyd certificate probe (2026-10-05, A/B scaffolding; the defaults run
 * no probe and leave the output byte-identical).  A probe builds the dual of
 * the CURRENT sites -- exactly what the attempt would emit if Lloyd stopped
 * there -- and scores it with the ladder's own winding certificate (and, when
 * tracing, its topology certificate); the sites are not touched.
 *   CVT_PROBE_TRACE 1: probe after every Lloyd iteration and log the scores
 *     per attempt ("CVT-probe:"), to fit an abort rule offline.
 *   CVT_PROBE_ITER k > 0 with CVT_PROBE_ABORT_BAD b >= 0: abandon an attempt
 *     whose dual after k iterations has more than b winding-shortcut faces,
 *     as a winding failure of that rung.  OUTPUT-CHANGING for every attempt
 *     that would have passed (or failed topology) at the end; adopt only from
 *     a measured A/B.
 *   CVT_PROBE_ABORT_TOPO 1 (with CVT_PROBE_ITER k): also abandon an attempt
 *     whose dual after k iterations already fails the topology certificate,
 *     as a TOPOLOGY failure of that rung (the ladder's topology rule).
 *     OUTPUT-CHANGING in the same way; an early topology change can recover
 *     by the last iteration, so this can retain a chart that would pass.
 *   CVT_PROBE_ABORT_TOPO 2 ("safe"): the topology abort only while a topology
 *     retry remains -- there both failure kinds retry at the same next rung --
 *     and afterwards abort only on winding with the topology still intact.
 *     It never turns an accepted chart into a retained one (replay of 611
 *     charts: 0 such; 6 accepted one rung denser; CVT -16.6% at k=3, T=20). */
#define CVT_PROBE_TRACE              0
#define CVT_PROBE_ITER               3    /* B2G */
#define CVT_PROBE_ABORT_BAD         20    /* B2G */
#define CVT_PROBE_ABORT_TOPO         1    /* B2G */
/* CVT_MANIFOLD_GUARD 1 (2026-10-05, A/B lever; OUTPUT-CHANGING): a CVT candidate
 * that fails the topology certificate with a non-manifold component (~59% of
 * the measured topology failures: the restricted-Delaunay dual grew a >2-face
 * edge or a bowtie) gets the output stage's manifold guard -- resolve >2-face
 * edges, split pinch vertices, no reorientation -- and BOTH certificates are
 * re-run on the guarded mesh; it is accepted only if they pass. */
#define CVT_MANIFOLD_GUARD           1    /* B2G */
#define CVT_MIN_FACES_FOR_REMESH    400    /* retain already-small dense charts        */
/* OverlapSep lifted multicut: cap on Kernighan-Lin moves per bipartition
 * update.  0 = unlimited = the vendored andres behaviour (default).  A cap is
 * OUTPUT-CHANGING (2026-10-05 A/B lever: big components make 9-11M moves). */
#define MULTICUT_KL_MAX_INNER        0
#define CVT_PARALLEL_MIN_SITES      256    /* Lloyd site loop goes OpenMP-parallel at
                                           * or above this many sites; results are
                                           * identical either way (2026-10-04)     */

/* GRADED density (the pipeline default): the CVT target edge length varies with
 * depth into the owned box -- fine (weldable) near the cube faces, coarse in the
 * interior. The seam edge length is DERIVED from the seam-weld bridge cap so seams
 * close by construction: a bridge triangle survives only if its longest edge
 * <= 2*BRIDGE_RHO_MAX (=6 vox, pinned by the 7-vox inter-wrap clearance), so the
 * seam band targets well under that. This replaces hand-tuning one global ratio to
 * straddle the cap. See src/remesh/sizing_field.h. */
#define CVT_SEAM_EDGE     (1.2f * BRIDGE_RHO_MAX)  /* ~3.6 vox: seam-band target edge, DERIVED;
                                                    * invariant CVT_SEAM_EDGE < 2*BRIDGE_RHO_MAX. */
#define CVT_INTERIOR_EDGE   13.0f  /* vox: deep-interior target edge (the one coarseness knob) */
#define CVT_SEAM_BAND        2.0f  /* vox: flat full-density pad inward from each owned-box plane.
                                    * THIN RIM (was 6.0): just past the 1-vox trim inset, so only
                                    * the ring that survives to become the seam is dense. */
#define CVT_SEAM_RAMP       10.0f  /* vox: smoothstep ramp width seam->interior (was 30.0; the
                                    * 6+30 band covered most of a core-dense cube -> 1.32M faces).
                                    * |grad h| ~0.94 at 10 vox -- steeper than the documented 0.47
                                    * comfort point, so watch ramp-ring min-angle in the A/B;
                                    * ~8-12 is the floor before ramp-ring quality degrades. */

#define CVT_TARGET_RATIO         0.0025f  /* Legacy/diagnostic uniform-density ratio.
                                           * Scroll runs with an axis and pitch derive their
                                           * default site count from physical area and
                                           * CVT_TARGET_SPACING_PITCH instead.  An explicit
                                           * --cvt-ratio or VES_CVT_RATIO overrides that default
                                           * for density ablations.  Axis-free callers retain
                                           * this ratio as a compatibility fallback. */
#define CVT_MIN_SITES               50    /* floor: a component needs at least this many
                                           * generators to form a valid RVD dual; small sheets
                                           * never simplify below it. */
/* Post-weld cleanup (grid_weld terminal step — WeldCleanup_process).
 * The BPA seam bridge leaves slivers / zero-area faces / T-junctions the
 * per-cube CVT never sees (CVT runs before the weld). Flip-first, then guarded
 * collapse. Thresholds mirror seam_audit's --degen census so what the audit
 * flags is what the cleanup targets. */
#define WELD_CLEANUP_SLIVER_MIN_ALT   0.10  /* triangle min-altitude < this (vox) => sliver  */
#define WELD_CLEANUP_DEGEN_AREA       1e-3  /* triangle area < this (vox^2)       => degenerate */
#define WELD_CLEANUP_MAX_COLLAPSE_LEN 5.0   /* never collapse an edge longer than this (vox);
                                             * < the ~7 vox inter-wrap clearance, so a collapse
                                             * can never fuse two scroll wraps */
#define WELD_CLEANUP_FLIP_ROUNDS      8     /* Surazhsky-Gotsman flip rounds (to convergence) */

/* Weld-time seam-band refinement (SeamRefine_process, grid_weld pre-bridge).
 * Makes uniform-coarse CVT cubes bridgeable without per-cube dense rims: the
 * band next to each detected seam plane is subdivided (+flipped) into
 * well-shaped ~target triangles. The target is pinned by the bridge's priming
 * geometry: a hinge ball reconstructs only when the front triangle's
 * CIRCUMRADIUS <= rho <= BRIDGE_RHO_MAX (ball_pivot.c sphere_center), and a
 * near-equilateral triangle of edge e has circumradius e/sqrt(3), so
 * 3.5/1.73 ~ 2.0 <= the adaptive rho (~2.6 at a 3.5-vox front median). Also
 * matches CVT_SEAM_EDGE (~3.6), the rim size the graded runs PROVED weldable.
 * NOTE plain boundary-midpoint splitting alone cannot work: fan children keep
 * the far apex and their circumradius stays ~5 > rho at every depth -- the
 * interior band splits + flips are what make the band well-shaped. */
#define SEAM_REFINE_TARGET_VOX      3.5f  /* band edge-length target (vox) */
#define SEAM_REFINE_MAX_ROUNDS      8     /* split-round cap: 13 -> 3.5 needs 2
                                           * halvings, but the independent-set
                                           * face locks throttle a face to one
                                           * split/round; 8 converges with margin */

/* Post-recoarsen seam-band CVT beautification (SeamBandCvt_process). The
 * guarded collapse leaves the band collapse-scarred and anisotropic next to the
 * blue-noise CVT interior; this re-meshes each band patch with the SAME
 * CVT/RVD engine, pinned-boundary (junction ring + hole rims immutable,
 * bit-exact -> conforming stitch, open boundaries unchanged) and FAIL-CLOSED
 * (per-patch conformity + Euler/manifold/connectivity gates; a rejected patch
 * keeps its recoarsen-quality geometry). Runs AFTER recoarsen: the coarse band
 * is a far cheaper RVD input, and the collapse pass doubles as the fallback. */
#define SEAM_BANDCVT_BAND_VOX      14.0   /* face eligibility: any vert within this of a
                                           * detected plane (== recoarsen band -> the CVT
                                           * sees exactly the collapse-touched region) */
#define SEAM_BANDCVT_H_VOX         13.0   /* band target edge == CVT_INTERIOR_EDGE, so the
                                           * band matches the per-cube interior density and
                                           * the weld disappears visually */
#define SEAM_BANDCVT_ITERS         10     /* Lloyd/CWF iterations per patch (12 is the
                                           * per-cube default; bands are simpler strips) */
#define SEAM_BANDCVT_MIN_FACES     64     /* leave dust patches alone */
#define SEAM_BANDCVT_TILE_VOX      96.0   /* in-plane tile size: the fail-closed blast
                                           * radius. Untiled, the band lattice is ONE
                                           * grid-spanning patch and any single gate trip
                                           * rejects the whole band (measured). ~Cube-scale
                                           * tiles keep patches cheap and rejections local
                                           * (a core fold rejects its tile only). */
#define SEAM_BANDCVT_FINE_FRAC     0.10   /* process a patch only if >= this fraction of
                                           * its edges is < 0.6*h: pass B (half-tile
                                           * offset) then re-meshes only pass A's border
                                           * strips + rejects instead of churning accepted
                                           * CVT interiors. */

/* Post-bridge seam-band recoarsening (WeldCleanup_recoarsen_seam). The weldable
 * fine seam band (thin graded CVT rim now; weld-time refinement later) is only
 * needed WHILE bridging + filling; once the seam is closed the band is collapsed
 * back toward the coarse budget. Length-based, band-restricted guarded collapse:
 * same link-condition / normal-flip / boundary-preserving guards as the sliver
 * cleanup, so open boundary loops (grid edges, the next hierarchical level's
 * seams) exit BIT-IDENTICAL -- that boundary preservation is the hierarchical
 * composability guarantee. Fusion safety does NOT come from the band (which
 * only SELECTS candidates spatially): it comes from collapse contracting
 * EXISTING edges only, plus the WELD_CLEANUP_MAX_COLLAPSE_LEN cap (5 < 7-vox
 * inter-wrap clearance). The band settles at ~5-10 vox edges, not the 13-vox
 * interior -- do NOT raise the cap to chase the last factor. ORDERING is
 * load-bearing: recoarsen runs AFTER every hole closer (fills gate on extent;
 * a pre-fill recoarsen coarsened slit rims past the gates: 9 -> 188 open seam
 * loops on the 4x5x5). */
#define WELD_RECOARSEN_BAND_VOX      14.0   /* verts within this of a detected seam plane are
                                             * candidates. Covers the graded rim + ramp
                                             * (CVT_SEAM_BAND 2 + CVT_SEAM_RAMP 10 + margin);
                                             * harmless when wider -- interior edges (~13 vox)
                                             * are never below the length threshold. */
#define WELD_RECOARSEN_BELOW_VOX      5.0   /* collapse band edges shorter than this (vox);
                                             * == WELD_CLEANUP_MAX_COLLAPSE_LEN so the ~3.6-vox
                                             * rim edges are candidates (3.0 missed them: the
                                             * rim merged nothing and only bridge tris shrank) */
#define WELD_RECOARSEN_MAX_ROUNDS     8     /* collapse-round cap (1-ring locking clears ~half
                                             * a chain per round; 2.0 -> ~5 vox needs ~3) */

/* Isotropic incremental remeshing (Remesh_isotropic quality pass).
 * Botsch-Kobbelt / Surazhsky-Gotsman: split long edges, collapse short edges,
 * flip for max-min-angle, tangential relax. Interior-only (boundary frozen),
 * same target face count, fail-closed. Runs AFTER decimation to repair the
 * slivers / coarse-center-vs-fine-rim anisotropy left by collapse-only meshes. */
#define REMESH_ITERS               5      /* outer split/collapse/flip/relax iterations */
/* Split/collapse band deliberately WIDER than the textbook 4/3-4/5: the input is
 * an already-decimated mesh whose flip+smooth maintenance has converged,
 * so a tight band just churns good geometry into slivers with no net gain. Only
 * genuinely-coarse edges (>1.5 L) are split and genuine needles (<0.5 L) removed;
 * flip + tangential relax carry the rest. */
#define REMESH_SPLIT_RATIO         1.5f   /* split   edges > ratio*L (coarse only) */
#define REMESH_COLLAPSE_RATIO      0.5f   /* collapse edges < ratio*L (needles only) */
#define REMESH_RELAX_LAMBDA        0.1f    /* tangential Laplacian step             */
#define REMESH_SPLIT_MAX_ROUNDS    4       /* inner split rounds per iteration      */
#define REMESH_COLLAPSE_MAX_ROUNDS 6       /* inner collapse rounds per iteration   */
#define REMESH_FLIP_MAX_ROUNDS     8       /* inner flip rounds per iteration       */
#define REMESH_FACE_COUNT_TOL      0.10f   /* accept only if |nf_out - F| <= tol*F  */
#define REMESH_MAX_COLLAPSE_LEN    6.0f    /* never collapse an edge longer than this (vox);
                                            * < the ~7 vox inter-wrap clearance, so a collapse
                                            * can never fuse two scroll wraps (belt-and-braces
                                            * atop the interior-only + link/fold guards) */
#define WELD_CLEANUP_COLLAPSE_ROUNDS  6     /* guarded short-edge collapse rounds             */

/* Threading */
#define PARALLEL_VERTEX_CUTOFF 1000  /* don't parallelize below this */
#define PARALLEL_FACE_CUTOFF   2000

/* Halo-overlap grid stitching */
#define HALO_PIN_EPS 1.5f  /* voxels: pin verts within this distance of an
                            * integer-cube_size boundary. This is the FULL
                            * pin radius — verts further into the halo are
                            * LOP-projected and CVT-remeshable. Wider
                            * halo (halo_voxels) is still loaded for MC
                            * determinism; only the pin set is tight.
                            *
                            * Was halo_voxels + 0.5 (=8.5 at halo=8) until
                            * 2026-05 — that pinned the entire 8-voxel
                            * halo band, leaving a dense ring of
                            * un-collapsible triangles around each seam.
                            * Narrowing to 1.5 vox keeps only the verts
                            * that will actually weld (seam plane ±0.5
                            * MC half-voxel slack on either side). */

/* Zipper — cross-cube T&L chain-stitch (no welding, bridge triangles only) */
#define ZIP_WALL_CAP_TOL          1.0f  /* voxels: cap detected by median Y within tol of wall */
#define ZIP_WALL_CAP_NORMAL_MIN   0.9f  /* |n·ŷ| threshold for a face to count as a Y cap */
#define ZIP_WALL_BAND             6.0f  /* voxels from wall plane to qualify as wall boundary */
#define ZIP_CHAIN_MATCH_DIST_MAX  60.0f /* voxels: reject pair if (X,Z) centroid dist exceeds.
                                           Tolerant because long open-path chains can have
                                           centroids near the cube center, far from any
                                           individual closed loop's centroid in the other cube. */
#define ZIP_CHAIN_MATCH_NDOT_MIN  0.8f  /* reject pair if |avg(n_A) · avg(n_B)| below */
#define ZIP_CHAIN_LEN_WEIGHT      0.1f  /* score weight for |len_A - len_B| */
#define ZIP_CHAIN_NORMAL_WEIGHT   2.0f  /* score weight for (1 - |n_A · n_B|) */
#define ZIP_FOLDOVER_NEAR_VOX     4.0f  /* bbox padding for triangle-tri intersection diagnostic */

/* Step 0 — patch repair (src/remesh/patch_repair.c): local tangent-plane
 * Delaunay re-triangulation of BPA "lightning-bolt" tear patches. Per
 * connected sheet only; every gate failure leaves the patch untouched.
 * Opt-in via env PATCH_REPAIR=1 while under validation. ball_pivot-style
 * local mirrors of these live in patch_repair.c. */
#define PR_TEAR_MAX_EDGES     64    /* boundary cluster larger than this is not a tear */
#define PR_PATCH_RINGS         2    /* face rings grown around a tear                   */
#define PR_PATCH_MAX_FACES   256    /* patch bigger than this is skipped                */
#define PR_PATCH_MAX_VERTS   512
#define PR_PLANAR_MAX_THICK 0.75f   /* sqrt(smallest PCA eigenvalue) cap, vox           */


/* ---- scroll axis tracking (scroll_axis_track, src/whole/axis_track.c) ------
 * Regime: PHerc0139 at 9.36 um (pitch ~9.5 vox, drift up to ~0.24 vox/vox).
 * Revalidate the windows and caps when the input scale changes. */
#define AXIS_TRACE_SLAB_VOX        64.0   /* z-slab thickness per table row */
#define AXIS_TRACE_LOCAL_R        250.0   /* samples within this radius of the running centre feed the primary fit */
#define AXIS_TRACE_TRIM_FRAC        0.60  /* IRLS keeps the best 60% by normal-line residual */
#define AXIS_TRACE_IRLS_ROUNDS      5
#define AXIS_TRACE_MIN_SAMPLES   1500     /* primary fit needs this many in-window face samples */
#define AXIS_TRACE_RESERVOIR_R    400.0   /* vox: with a prior table only samples this close to the prior curve are kept (pass 2) */
#define AXIS_TRACE_MIN_COND         0.10  /* lambda_min / lambda_max of the in-window normal scatter */
#define AXIS_TRACE_MIN_SECTORS      9     /* of 12 30-degree sectors around the centre with kept samples */
#define AXIS_TRACE_VOID_R          50.0   /* vox: the umbilicus void test disc */
#define AXIS_TRACE_VOID_MAX         0.5   /* seed candidates need inner/annulus wrap density below this */
#define AXIS_TRACE_MAX_RESID_P50   40.0   /* vox: normal-line residual median above this abstains */
#define AXIS_TRACE_MAX_JUMP       150.0   /* vox from the trend prediction: else abstain (never hold) */
#define AXIS_TRACE_FWD_BWD_AGREE   25.0   /* vox: forward/backward pass disagreement abstains both */
#define AXIS_TRACE_SEED_GRID      128.0   /* vox: spacing of the seed start grid on the bottom slab */
#define AXIS_TRACE_RIDGE_MIN_ARC  270.0   /* deg: a polar ridge must span this much theta to vote */
#define AXIS_TRACE_POLAR_DTH        2.0   /* deg per theta bin of the polar raster */
#define AXIS_TRACE_POLAR_DR         1.0   /* vox per r bin of the polar raster */
#define AXIS_TRACE_POLAR_RMAX    1200.0   /* vox: polar raster radius */
#define AXIS_TRACE_RESERVOIR_FACES 400000 /* face samples kept per slab (reservoir; uniform over the slab in pass 1, local to the prior curve in pass 2) */
#define AXIS_TRACE_RESERVOIR_VERTS 500000 /* vertex positions kept per slab (reservoir) */
#define AXIS_TRACE_RASTER_VOX       4.0   /* occupancy raster cell for the contact sheet */
#define AXIS_TABLE_MAX_SLOPE        0.5   /* |d centre / dz| above this abstains the row */
#define AXIS_TABLE_MAX_GAP_ROWS     3     /* abstained gaps up to this many slabs are interpolated */
#define AXIS_TABLE_EXTRAP_VOX     128.0   /* explicit status=extrap rows emitted past the last lock */
#define AXIS_TABLE_MANIFEST_RETIRE 20.0   /* vox: a manifest point further than this from the derived seed is retired */

/* Fixed-source multiresolution scroll model. New experimental path; the
 * existing production lane is unchanged until the rung ladder qualifies it. */
#define SCROLL_SOURCE_VERSION 2u
#define SCROLL_MODEL_VERSION 3u
#define SCROLL_MODEL_EVIDENCE_REVISION 5u
#define SCROLL_MODEL_MAX_CUBES 32768u
#define SCROLL_MODEL_REGION_MAX_VERTICES 8000000u
#define SCROLL_MODEL_MAX_FACTORS 16000000u
#define SCROLL_MODEL_PHASE_BINS 64
#define SCROLL_MODEL_MAX_PROFILE_BINS 1048576
#define SCROLL_MODEL_MRF_ROUNDS 8
#define SCROLL_MODEL_MRF_WINDOW 4

/* Evidence units are source material intervals, never output triangles. */
#define MATERIAL_EVIDENCE_MIN_UNITS 4u
#define MATERIAL_EVIDENCE_MIN_SUPPORT 3.0
#define MATERIAL_EVIDENCE_CONTAMINATION_BUDGET 1.0
#define MATERIAL_FRONT_GAP 6.0
#define MATERIAL_FRONT_TANGENT_COS 0.9
#define MATERIAL_FRONT_PHASE_TOL 0.1
/* Full PHerc0139 count: 8,076,891 intervals / 904,611,792 bytes. Retain all
 * intervals or refuse, never a prefix. This bounds records, not evidence mass. */
#define MATERIAL_FRONT_INTERVAL_BYTES UINT64_C(1073741824)
#define MATERIAL_FRONT_MAX_BLOCK_SPLITS 4000000u
#define MATERIAL_FRONT_LENGTH_SCALE 8.0
/* Neighboring original triangles are correlated evidence. A boundary interval
 * of this physical length shares at most one MRF unit, across ALL partners.
 * This is an explicit robustness scale, not a calibrated independence length. */
#define MATERIAL_FRONT_CORRELATION_LENGTH 16.0

/* Nine-array observation grid payload only; source/scratch/export are extra.
 * Keep the established 48 GB ceiling. Serialize independent projective peels
 * separately instead of raising it or changing sampling/claimant selection. */
#define RIBBON_OBSERVATION_GRID_BYTES UINT64_C(48000000000)

/* Bounded initial constrained Q1 fitter. Refuse a too-large FREE direct solve;
 * never silently decimate observations or allocate a dense UV rectangle. */
#define QUAD_FIELD_MAX_CELLS 1000000u
#define QUAD_FIELD_MAX_UNKNOWNS 500000u
/* Node records plus packed hanging stencils, NOT total pipeline memory.
 * 400 MiB is below the old 424,000,000-byte million-node array alone. Cell
 * and free-factor limits remain separate; do not mistake known data for DOFs. */
#define QUAD_FIELD_MAX_NODE_BYTES (400u * 1024u * 1024u)
#define QUAD_FIELD_NULLSPACE_PIN 1e-11
#define SCROLL_QUAD_ROOT_CELLS 256
#define SCROLL_QUAD_MIN_STEP 2.0
#define SCROLL_QUAD_FIT_ERROR 0.5

/* Supported global fit: the old claimant-separated ribbon is the observation
 * surface, not a frozen fitted solution. All Q1 interiors solve together.
 * Finest elements retain the original PL diagonal and source samples.
 * Four checkpoints: 4, 2, 1 and 0.5 voxel continuous/mesh bounds. */
#define QUAD_RIBBON_GRID_STEP 2.0
#define QUAD_RIBBON_ROOT_CELLS 32
#define QUAD_RIBBON_INITIAL_ERROR 4.0
#define QUAD_RIBBON_LEVELS 4
/* Work scheduling only: never split a connected source component or change
 * its fitting tolerance. Oversized components remain explicit and still face
 * the constructor/free-factor/storage guards. These are not LOD thresholds. */
#define QUAD_RIBBON_BATCH_FACES 1000000u
#define QUAD_RIBBON_BATCH_VERTICES 500000u
/* Independent whole-component jobs; each owns its arenas and output path.
 * Bound simultaneous copies/fields, not just each local solve. TAUCS remains
 * serialized because its legacy ordering routines have process-global state. */
#define QUAD_RIBBON_BATCH_WORKERS 4u
/* Complete 21^3 preflight: the intact 19,255,933-face primary component
 * needs 425,408,160 aligned copy bytes; every other member needs <22 MB
 * per part. At most BATCH_WORKERS copies are resident. This is only input
 * storage: independent cell, free-factor and node-storage guards remain. */
#define QUAD_RIBBON_BATCH_INPUT_BYTES (512u * 1024u * 1024u)

/* Exact raster overlap diagnostics: sparse encountered component pairs, never
 * a C*C table. Excluding isolated points, 21^3 has 47,560 primary surface
 * components (18,095,628,800 B dense) and 83,905 in extras (56,320,392,200 B).
 * Bounds both hash tables while rehashing; other raster/arena storage is extra.
 * Refuse the bake on exhaustion, never omit counts or alter pixel ownership. */
#define RAWTEX_CONFLICT_HASH_BYTES (64u * 1024u * 1024u)

/* Ink-model surface volumes (sheet_layers, 2026-09-29).  The 9 um ink family
 * (ink_9um, reader-v2) reads the centred 17 layers of an aligned 21-layer stack
 * (villa aligned21 corpus, labels at depth//2), one native voxel per layer,
 * layer index increasing INWARD toward the axis (docs/ink9um.md, W043 control:
 * outward order scored AUC 0.389, inward 0.768).  Depth zero is the mesh, i.e.
 * the F0 recto-surface midline; the model's +-2 layer training jitter and
 * reader-v2's best-quality window mean absorb a small reference offset.  The
 * grid is the review bake's (1 px per UV unit), so the ink map overlays
 * sheet_rawtex.tif; the face gates and missing-RAW reach are the bake's
 * (obj_bake_raw defaults; review --normal-range 4 + 2 trilinear pad). */
#define SHEET_LAYERS_DEPTH 21
#define SHEET_LAYERS_STEP_VOX 1.0
#define SHEET_LAYERS_OFFSET_VOX 0.0
/* --v8in: the 24-layer contract of the ink-8um v8-in models (YoussefMoNader/ink-8um-v8in and its
 * PHerc1447 fine-tune): offsets -11.5..+11.5 vox at SHEET_LAYERS_STEP_VOX, layer index inward as
 * ever (2026-09-29; the default 21-layer volume is reader-v2's). */
#define SHEET_LAYERS_V8IN_DEPTH 24
#define SHEET_LAYERS_NORMAL_SMOOTH 2      /* one-ring passes over oriented normals */
#define SHEET_LAYERS_TILE_COLS 1024       /* work tile: ~70 MB per thread at H = 3,000 */
#define SHEET_LAYERS_CHUNK 128
#define SHEET_LAYERS_BAKE_REACH_VOX 6.0
#define SHEET_LAYERS_STRETCH_RATIO 4.0
#define SHEET_LAYERS_STRETCH_FLOOR 25.0
/* Seam fill between abutting charts: vmesh_tifxyz v2 (First Letters, 2026-09-27) closes gaps of
 * at most 2 px whose two sides lie within 4.5 vox in 3D; on the PHerc0139 10^3 sheet 92% of the
 * review bake's extra pixels are such gaps.  Passes let seam crossings close. */
#define SHEET_LAYERS_SEAM_REACH_PX 2
#define SHEET_LAYERS_SEAM_TOL_VOX 4.5
#define SHEET_LAYERS_SEAM_PASSES 3
/* Context apron (sheet_layers --apron, 2026-09-29): reader-v2 on our PHerc0139 10^3 render loses ~0.11 AUC
 * within 16 px of a piece edge (vesuvius-c-f8 held-out strata); edge pixels get context from the sheet's own
 * quadric continuation up to APRON_PX out (half the 128 px model patch), fitted over APRON_FIT_PX with one fit
 * per APRON_CELL_PX cell of border pixels, sampling every APRON_STEP_PX.  The quadric keeps a radius-100 turn
 * within 0.1 vox 9 px out and 0.3 vox 17 px out (selftest). */
#define SHEET_LAYERS_APRON_PX 64
#define SHEET_LAYERS_APRON_FIT_PX 48
#define SHEET_LAYERS_APRON_CELL_PX 8
#define SHEET_LAYERS_APRON_STEP_PX 4
/* Surface regularisation (sheet_layers --smooth, 2026-09-29): on held-out PHerc0139 reader-v2 reads our
 * render better than the team's away from edges and chart steps (0.891 vs 0.884) EXCEPT where our mesh
 * wobbles: normal > 8 deg off the team's smooth surface (-0.07..-0.09 AUC) or depth jitter >= 0.4 vox over
 * 9 px (to -0.17; output/ink_sf_improve_20260929/geomdiag).  A masked Gaussian of SIGMA_PX over the sheet's
 * points and normals; pixels move along the smoothed normal only, clamped to CAP_VOX.  A radius-100 turn
 * stays within 0.12 vox at sigma 4 (selftest). */
#define SHEET_LAYERS_SMOOTH_SIGMA_PX 4.0
#define SHEET_LAYERS_SMOOTH_CAP_VOX 1.5
/* Step blending (sheet_layers --stepblend, 2026-09-29): within 32 px of a 3-D step between charts (6% of the
 * PHerc0139 10^3 yardstick, 18% of the PHerc0343_c text band) reader-v2 loses ~0.07 AUC and normal-only
 * smoothing does not recover it (the steps are tangential tears, p50 2.6 vox).  Near steps each point moves
 * toward a Gaussian-weighted local linear fit (SIGMA_PX) of its neighbours, weighted by the step strength
 * spread over SPREAD_PX; REACH_VOX pads the RAW table for the moved points. */
#define SHEET_LAYERS_STEP_SIGMA_PX 4.0
#define SHEET_LAYERS_STEP_SPREAD_PX 8.0
#define SHEET_LAYERS_STEP_REACH_VOX 4.0
/* sheet_layers --window: faces within this many UV units (px) of the requested columns are kept, so the
 * seam fill, the apron (64 px + a 48 px fit + an 8 px cell) and every tile halo see the same neighbourhood
 * as in a whole-sheet render. */
#define SHEET_LAYERS_WINDOW_PAD_PX 512.0

/* Parallelize only independent clearance projections. Candidate traversal and
 * minimum fold retain serial order. 65,536 pairs use 1 MiB of chunk arrays,
 * independent of scroll size; this is not a cap on considered pairs. */
#define INTERSECTION_CLEARANCE_CHUNK ((size_t)1 << 16)
#define INTERSECTION_CLEARANCE_PARALLEL_MIN 128u

/* Inspection textures: bounded images at native bake density, with room for
 * whole-face overlap gutters. A too-long UV edge fails, never downsamples. */
#define TEXOBJ_TILE_PIXELS 4096
#define TEXOBJ_MAX_TILE_PIXELS 8192
#define TEXOBJ_GUTTER_PIXELS 2

/* ============================================================================
 * Chart assembly (src/assemble, sheet_assemble.exe) -- the 2026-09-07 lane.
 * The units are the per-cube mesh charts kept whole; no axis, no pitch
 * constant, no integer winding.  Every value below is REGIME-BOUND (rule 26):
 * re-derive per rung and per scroll, and record the derivation.
 * ==========================================================================*/
/* Charts with less 3-D area per face than this are prediction blobs meshed at
 * voxel pitch (measured 2026-09-05: blobs 0.15-0.5 vox^2/face, papyrus 30-65,
 * fixtures 1.9): 78% of the 4x5x5 pile's vertices and 1.9% of its area. */
#define ASM_BLOB_DOUBLE_SIDED  0.5   /* BLOB = a surface that has ITSELF within 1.5-8 vox along its
                                      * own normal on half its vertices (a fused prediction meshed
                                      * as a closed ball or a thick slab).  A thin sheet never does:
                                      * the next wrap is another chart 9+ vox away.  MEASURED
                                      * 2026-09-08 on the F0 centre crop: the old rule (area/face
                                      * < 1.0) dropped 18.5% of the pile's area as "blobs" because
                                      * the CVT winding-certificate retries remesh good sheets at
                                      * 4-8x density (area/face quantized at 4.49/2.23/1.11/0.55),
                                      * so the sheet 'died' where the prediction was solid. */
#define ASM_BLOB_AREA_PER_FACE 0.2   /* Legacy config/cache compatibility only. A face-area
                                      * threshold cannot identify physical material. */
/* Confetti below this 3-D area (vox^2) never enters the layout. */
#define ASM_MIN_CHART_AREA 100.0
/* A chart whose flattening has a singular value outside [1-band, 1+band]
 * on any face is SUSPECT (lower prior weight, first cut candidate). 0.05 is
 * the unroller_v2 acceptance band; papyrus is developable to ~1%. */
#define ASM_STRESS_BAND 0.05
#define ASM_FLATTEN_ITERS 30
/* Free-boundary conformal (LSCM) seed offered to a chart whose Tutte-seeded
 * map stays outside the stress band (2026-09-25). A crushed scroll's layers
 * turn back inside single cubes; those charts are developable, but a circular
 * Tutte seed compresses them so far that guarded ARAP stops strained, and the
 * relate gates then refuse physically continuous turn seams as cross-wrap
 * (PHerc1447 eye slab: 26 of 32 refused turn seams pass on near-isometric
 * maps). Accepted only through the certified recovery gate; charts inside the
 * band are bitwise unchanged. 0 disables. */
#define ASM_FLATTEN_CONFORMAL_RECOVERY 1
/* Local original-metric (band) recovery budget, 2026-09-28. Over 3,054
 * recoveries in 20 First Letters logs the success rate falls with the number
 * of strict failures it starts from: 95.6% at 1, 52% at 5-16, 20.8% at
 * 65-256, 7.4% at 257-1,024 and 2.0% above, while every failure runs the full
 * 1,200 L-BFGS steps. Successes need a p90 of 24-466 steps. On PHerc0343_c
 * crumpled-chart rescues spent 998 of 1,800 s here (196 charts ran to
 * the 60 s cap with nothing certified). A recovery starting from more than
 * MAX_BAD strict failures is not attempted; the rest stop after MAX_STEPS
 * (keeps 97% of the measured successes, saves ~62% of the steps). */
#define ASM_FLATTEN_BAND_RECOVER_MAX_BAD 256
#define ASM_FLATTEN_BAND_RECOVER_MAX_STEPS 400
/* Seam correspondences across the cube gap: trim inset 1 vox per side plus
 * BPA erosion ~1.2 gives ~4.4-vox gaps; 3.5 vox is the in-tree pair gate
 * (group_graph.h) and stays under half the 7-vox inter-wrap clearance. */
#define ASM_SEAM_MAX_VOX 3.5
/* Continuation runs follow original mesh boundary arcs on both sides. These
 * are the existing run budgets, measured in source length instead of UV/PCA
 * extent. Short observations remain obligations once a full run is present. */
#define ASM_CONT_RUN_MIN_SAMPLES 6u
#define ASM_CONT_RUN_MIN_LENGTH 8.0
#define ASM_CONT_RUN_MAX_STEP 16.0
#define ASM_CONT_RUN_MAX_LENGTH_ERROR 4.0
#define ASM_SEAM_MIN_LEN 30.0
#define ASM_SEAM_NORMAL_DOT 0.8
/* Tangency gate: a pair whose displacement runs more than this along the
 * normal (per-pair median) is a face-to-face CONTACT of two wraps. */
#define ASM_TANGENCY_MAX_VOX 1.75
/* Tangency rejections are ledgered as ASM_REL_CONTACT relations without
 * correspondences (2026-09-17: the flag was documented as that ledger but was
 * never set in production, so the layout-join veto ASM_JOIN_VETO_FLAGS never
 * fired).  0 = the pair leaves no relation behind. */
#define ASM_RELATE_LEDGER_CONTACT 1
/* THE AXIS DERIVED FROM THE MATERIAL (asm_axis_derive.c, stage `axis`, 2026-09-17).  Face
 * samples of the cleaned charts, at most this many per chart (area-weighted), projected
 * onto the current polyline and binned by arc length into slabs in the LOCAL tangent frame;
 * per slab the point closest to the in-plane normal lines by Cauchy IRLS, the scale
 * annealed from the first value to the second over the rounds; a slab locks with at least
 * the sample count, a conditioning (lambda_min / lambda_max of the weighted normal scatter,
 * ~35 degrees of aperture at 0.03) and a residual median under the limit; the locked
 * centres go through the LOESS of a loaded table and the whole is iterated.  Without a
 * prior the seed is found on z-slabs from a grid of starts: the void-qualified attractor
 * with the lowest residual (the tracker's doctrine: never rank by support). */
#define ASM_AXIS_DERIVE_SAMPLES_PER_CHART 256
#define ASM_AXIS_DERIVE_SLAB_VOX 64.0
#define ASM_AXIS_DERIVE_ITERS 3
#define ASM_AXIS_DERIVE_MAX_AXIAL 0.7        /* |n . t| above this: a face carries no centre information */
#define ASM_AXIS_DERIVE_LOCAL_R 250.0        /* the window about the running centre that feeds a slab's fit (the first two rounds use twice it);
                                              * measured 2026-09-17: without it the whole-slab fit lands 39 vox rms from the 4x5x5's trusted table
                                              * (b 1.02 -> 0.90) and 130-360 vox off on the big rungs -- the evolute cusps of flattened wraps */
#define ASM_AXIS_DERIVE_WINDOW_ROUNDS 8
#define ASM_AXIS_DERIVE_CAUCHY_VOX0 48.0
#define ASM_AXIS_DERIVE_CAUCHY_VOX 12.0
#define ASM_AXIS_DERIVE_IRLS_ROUNDS 6
#define ASM_AXIS_DERIVE_MIN_SAMPLES 500
#define ASM_AXIS_DERIVE_MIN_COND 0.03
#define ASM_AXIS_DERIVE_MAX_RESID 80.0       /* the tracker abstains at 40; pherc343's sections read 47-69 on every z-slab (2026-09-17), so the
                                              * bar admits them and the pose / placement judge the frame (A/B: 40 locks nothing there) */
#define ASM_AXIS_DERIVE_SEED_SLAB 128.0
#define ASM_AXIS_DERIVE_SEED_GRID 128.0
#define ASM_AXIS_DERIVE_SEED_SAMPLES 20000
#define ASM_AXIS_DERIVE_VOID_R 50.0
#define ASM_AXIS_DERIVE_VOID_MAX 0.5
/* A derived curve replaces the configured frame only when at least this fraction of its slabs
 * locked and its rows sit within this rms of the smoothed curve; otherwise it is reported and the
 * configured frame stands (2026-09-17: the 21x5x5, a column beside its umbilicus, locks 20 of
 * 51 slabs at 182 vox rms -- evolute attractors inside the column, not an axis). */
#define ASM_AXIS_DERIVE_ACCEPT_LOCK 0.5
#define ASM_AXIS_DERIVE_ACCEPT_RMS 48.0      /* the 4x5x5's own tracker table sits 14.6 vox rms off its curve, the CT prior 21.5 */

/* Unimodality a seam must reach to be the FIRST join between two otherwise
 * disconnected blocks (0 = off).  Such a seam is uncorroborated and
 * load-bearing: on the familiar 4x5x5, 14 relations in the bottom tail
 * (unimodality 0.80-0.99 against an accepted median of 0.991) chained old
 * components of 239+59+14+12+11 charts into one 358-chart primary, whose
 * layout then blocked the correct seam placement of a 72-chart, 754k vox^2
 * component.  A relation that only corroborates an existing connection keeps
 * the ordinary ASM_SEAM_UNIMODAL bar. */
#define ASM_SEAM_BRIDGE_UNIMODAL 0.95
/* The premium's pass unions in descending unimodality and asks "is this a
 * bridge SO FAR", so two independent marginal seams joining the same pair of
 * blocks demote each other: the first is uncorroborated when it is tried, the
 * second because the first was demoted.  With this on, a seam is only
 * load-bearing when it is a CUT EDGE of the whole gate-accepted graph.
 * Replayed from the 09-17 ledgers (analysis only): 384 of the 21x5x5's 969
 * demotions and 421 of pherc343's 1,888 are corroborated by another seam, and
 * the 4x5x5's 67 include 19 -- components after relate 2,325 -> 2,136,
 * 6,313 -> 6,085 and 131 -> 122.  0 until the A/B through placement. */
#define ASM_SEAM_BRIDGE_CORROBORATED 0
/* A block below this area (vox^2) is a leaf, not a weld: a seam attaching it
 * keeps the ordinary ASM_SEAM_UNIMODAL bar instead of the bridge premium
 * (0 = off).  The premium guards joins between components; at the 21x21x21
 * it also strands single charts whose only seam is marginal, and region
 * workers grow along required-source seams only, so such a chart is never a
 * candidate.  The 2026-09-24 masked-ends run left 100.5 M vox^2 (11.3% of the
 * source) in required-source components below the 20,000 vox^2 region minimum;
 * 5,423 of those charts (30.4 M) hang off placed material by seams relate had
 * ACCEPTED (median unimodality 0.897, rms 0.91) and the premium demoted: 23.3 M
 * of it true leaves (one such seam), 8.7 M corroborated by a second seam
 * (which ASM_SEAM_BRIDGE_CORROBORATED would restore).  The value is the
 * repair's region minimum.  A/B pending (needs a new inventory). */
#define ASM_SEAM_BRIDGE_LEAF_AREA 0.0
/* MEASURED DEAD 2026-09-17, and the measurement is the reason the 21x5x5 and
 * pherc343 sheets looked the way they did.  The idea (09-16, never committed
 * but left in the working tree, so every big-rung number of that day carries
 * it): let the unimodality statistic reject a seam only when its RAW rigid fit
 * ALSO misses this rms, on the argument that correspondences fitting one rigid
 * transform within the audit's seam bar cannot contain a sheet switch.  On the
 * 4x5x5 that promotes 44 of 81 unimodality rejections back to joins.  It is
 * wrong: the statistic is the cross-wrap detector, and a fused pair of wraps at
 * the crumpled core fits a single rigid transform very well.  Three piles, one
 * exe apart, same caches:
 *   4x5x5     gates 6/8 -> 5/8, cross-wrap 0 -> 2, long edges 7 -> 18,
 *             overlaps 11,339 -> 12,185, area represented 97.44% -> 97.21%
 *   21x5x5    coverage 69.6% -> 52.0%, overlaps 724,508 -> 1,541,975, seams
 *             closed 4,345 -> 3,208, stacked (u,v) 8,158 -> 15,140; and before
 *             placement it merges 52% of the area into one component whose
 *             layout carries 41,403 contradicting chart pairs against 1,259
 *   pherc343  coverage 51.0% -> 15.5%, area placed 49.1% -> 20.7%
 * The constant stays as the record; nothing reads it. */
#define ASM_SEAM_UNIMODAL_RMS 2.0
/* The unimodality gate's verdict is recorded as ASM_REL_CROSSWRAP and measured
 * for EVERY pair that gets a rigid fit (2026-09-17).  Two blind spots made it
 * partial: an isometry rejection set WEAK and jumped straight past the
 * unimodality block, so the cross-wrap detector never ran on 1,971 of
 * pherc343's pairs and 356 of the 21x5x5's; and a seam the detector DID reject
 * was handed to placement as evidence anyway (pherc343 3,041 of them, 21x5x5
 * 1,220, the 4x5x5 68) because WEAK means both "rejected" and "placement
 * anchor".  The statistic costs ~200 random correspondence pairs, so measuring
 * it always is free.  A SHORT seam (12-30 vox) still cannot be measured: the
 * test needs 8 sampled spans of 8+ vox. */
#define ASM_WRAP_MEASURE_WEAK 1
/* Negative evidence: a seam carrying ASM_REL_CROSSWRAP is refused as a placement anchor, as a
 * layout join and as a discovery hypothesis, instead of being demoted to placement evidence.
 *
 * MEASURED 2026-09-18, all three together, one exe apart, both arms sharing the machine and
 * the 4,725-s budget.  It is the 21x5x5's first 3/8: FRAGMENTATION/coherence 49.7% FAIL ->
 * 82.9% PASS, coverage 72.7% -> 74.4%, stacked (u,v) 8,258 -> 6,414, (u,z) 15,250 -> 11,039,
 * post-placement contradiction 5.19e4 -> 4.51e4.  No gate regressed.  But the 4x5x5, which
 * carries only 70 such relations, places 72 of its 153 components instead of 105 on 8,475
 * anchors instead of 12,045: on a pile whose axis frame is armed those 70 seams are
 * load-bearing evidence the audits were already policing.
 *
 * So the master ships 0 and the veto is split three ways, because the three do different work:
 * the anchor veto is what cleans the 21x5x5's hop poses, the join veto is what costs it
 * lineages (39 layout joins contact-vetoed, 588 -> 738), and the discovery veto is untested
 * alone.  Set ONE of them to measure it. */
#define ASM_WRAP_NEGATIVE 0
/* apl_placement_seam: 0 = still an anchor, 1 = never an anchor, 2 = never an anchor on a pile
 * whose AXIS FRAME IS DISARMED.  2 is the reading the A/B points at: negative evidence should
 * bind where there is nothing better to check a pose against.  The 4x5x5 has 73,971 anchors
 * from the radius, a v pin and a turn model measured over 568 real turns, so its audits police
 * a bad cross-wrap pose and its 70 flagged seams are worth keeping; the 21x5x5 and pherc343
 * have no frame at all, and there the flagged seam simply wins. */
#define ASM_WRAP_VETO_ANCHOR   ASM_WRAP_NEGATIVE
#define ASM_WRAP_VETO_JOIN     ASM_WRAP_NEGATIVE   /* ASM_JOIN_VETO_FLAGS: never a layout join */
#define ASM_WRAP_VETO_DISCOVER ASM_WRAP_NEGATIVE   /* ad_usable: never a discovery hypothesis */
/* Isometry check: the MEDIAN relative discrepancy between the two charts'
 * seam parameterizations (|d_a - d_b| / d_a over random correspondence
 * pairs).  Two independent flattenings differ by up to twice the stress band
 * on a seam; a sheet switch inside the seam is a step of a wrap spacing. */
#define ASM_ISO_TOL 0.12
/* Position noise of one boundary correspondence, vox: the two charts' boundary vertices are
 * the mesher's own samples on either side of the 2-vox cube gap, so a pair is only known to
 * about a vertex spacing.  The isometry and unimodality tests compare pairs of
 * correspondences 8+ vox apart; without this budget a 1-vox error over 8 vox is a 12%
 * length discrepancy and a 0.125 rad angle, and both gates rejected genuine seams by the
 * hundreds on the centre-region piles (measured 2026-09-08: unimodal rejections 17% of
 * chart pairs on the 21x5x5 against 7% on the familiar, isometry 11% on the coarse
 * no-winding pile against 3%; the rejected seams fit rigidly at rms 1.9). */
/* MEASURED 2026-09-08: at 1.0 the budget raises connectivity everywhere (familiar 929 -> 965
 * joins, 21x5x5 largest component 510 -> 858 charts) and 23 of 24 checkable new joins are
 * genuine, but the merged components then carry the rare wrong join that no co-location audit
 * can see (the two wraps do not overlap in the component's own frame) and placement refuses
 * them whole: familiar 88.5% -> 50.8% placed.  OFF until placement can cut a component at the
 * join between its disagreeing anchor clusters; `relate.seam_noise_vox` in the config for A/Bs. */
#define ASM_SEAM_NOISE_VOX 0.0
/* clean2's single-drop pass (every flagged relation tried alone, kept when the cleaning score
 * rises).  MEASURED DEAD 2026-09-08: the score has no connectivity term, so a drop that splits a
 * component "resolves" its contradiction for free; the pass dropped 22-28 relations per pile,
 * the familiar's primary shrank 2.55M -> 0.76M vox^2 and placement fell 88.5% -> 43.4%.  Kept
 * in-tree, off; a split penalty in the score is the precondition for turning it on. */
#define ASM_CLEAN_SINGLE_DROPS 0
/* finish clean2 on its best-scoring audited state (else on the last).  OFF: the best-scoring
 * state is not the best for placement (the familiar's round-6 state scored 7.92e6 with a
 * non-sheet-like big component; the end of the extras pass scored 8.07e6 and placed 88.5%). */
#define ASM_CLEAN_KEEP_BEST 0
/* Layer-neighbour probe reach along the normal (vox) before a local layer
 * distance has been measured. */
#define ASM_LAYER_PROBE_VOX 25.0
/* LAYER CUT (asm_layer_cut, between relate and pose): a join path that connects two charts
 * relate found stacked one or more wraps apart WITHOUT winding around the axis crosses a
 * bridge between wraps; each such path nominates its most used join, and the nominated joins
 * are dropped until no witness path is left.  Measured 2026-09-22 on the source inventories:
 * the 10x10x10's largest source region holds 1.0 radial layers per (unwrapped angle, z) bin
 * and its 1,076 closing cycles all wind 0; the 21x21x21's region of 40,436 charts (60% of the
 * area) spans 3.1 turns with 20.5 layers per bin, and ~39k of its layer pairs are joined within
 * 16 joins where one turn at r 600-1500 is 30-80 joins.  Charts nearer the axis than
 * MIN_RADIUS have no usable angle and are neither traversed nor cut.  1 = on. */
#define ASM_LAYER_CUT 1
#define ASM_LAYER_CUT_MAX_HOPS 16
#define ASM_LAYER_CUT_MIN_RADIUS 128.0
#define ASM_LAYER_CUT_MIN_HITS 3
#define ASM_LAYER_CUT_MAX_PASSES 512
/* Contradiction raster cell (vox) and the continuous contradiction weight
 * smoothstep bounds as fractions of the LOCAL layer distance. */
#define ASM_CELL_VOX 8.0
#define ASM_CONTRA_LO 0.25
#define ASM_CONTRA_HI 0.60
#define ASM_CLEAN_ROUNDS 8
/* clean2 continues past ASM_CLEAN_ROUNDS while its last round was KEPT and gained at least
 * EXTEND_GAIN of the score (measured progress), up to MAX_ROUNDS and EXTEND_SECONDS since
 * clean2 began.  2026-09-22: the 10x10x10's 8th round gained 0.06% (the rule leaves it at 8
 * rounds); the layer-cut 21x21x21's 8th gained 1.5% with contradicted pairs still falling
 * (28,383 -> 17,768 over 8 rounds).  0 gain = the fixed round count. */
#define ASM_CLEAN_EXTEND_GAIN 1.0e-3
#define ASM_CLEAN_MAX_ROUNDS 48
#define ASM_CLEAN_EXTEND_SECONDS 900.0
/* SPLIT GUARD: a cleaning batch that separates material from its component (a dropped bridge
 * join, or a switch the drop triggers) must gain at least this fraction of the separated area in
 * score.  Splits were free (the audit compares claimants within one component, so parting two
 * blocks removes every contradiction between them while both still count as covered): on the
 * familiar the straightened poses of 2026-09-09 let clean2 part the 2.57M primary into 1.11M +
 * 0.70M + 0.47M vox^2 for gains of 0.8k-52k, and the 0.47M part then failed to place.  A refused
 * bridge is protected for the rest of the loop.  0 = off (the pre-2026-09-09 behaviour). */
#define ASM_CLEAN_SPLIT_MIN_GAIN 0.20   /* familiar A/B 2026-09-09: 0.02 -> gates 4/8, primary 1.87M, depth seams 0.101%; 0.20 -> 5/8, 2.16M, 0.056% (+273 stacked (u,z) cells, spine p90 8 -> 12) */
/* Relations whose robust weight falls below this after the pose solve are
 * switched off. */
#define ASM_SWITCH_OFF 0.2
/* Placement of disconnected components by measured turn vectors. */
#define ASM_PLACE_MIN_ANCHORS 12
#define ASM_PLACE_MAX_RMS 12.0
/* THE TURN LENGTH'S TWO MEASURED DEFECTS (2026-09-19, diagnosed offline on the 10x10x10's
 * stage5_anchors.csv against the 4x5x5 champion's).  Both estimators are in the same family and
 * both err in proportion to how far the pile sits from 2*pi*d, which is exactly the
 * champion/10x asymmetry -- the champion's layer coordinate IS a wrap index (dr/dlidx 16.3
 * against d 15.0), the 10x10x10's is not (7-35 against d 13).
 *
 * D1, GROWTH IS IN THE WRONG UNITS.  apl_measure_growth returns the median of |T_out| - |T_in|
 * per LIDX STEP -- 196.3 vox on the 10x10x10, 129.1 on the champion -- but apl_turn_for and
 * apl_turn_k consume it per PHYSICAL WRAP (lp->k).  Regressing the measured one-wrap turn on
 * the axis radius gives dT/dr = 0.96 x 2*pi (10x) and 0.95 x 2*pi (champion), so the offset-
 * curve rule 2*pi*d = 81.7 / 94.2 is the right number: the shipped value is 2.40x / 1.37x too
 * large, on 53.2% / 57.2% of all anchors.
 * 0 = the measured median (shipped).  1 = 2*pi*d, which is already the n < 3 fallback inside
 * apl_measure_growth and the loop's own initial value, so 1 is a REMOVAL, not new physics.
 * 2 = the fitted slope of T on r carried to d, clamped to [0.8, 1.25] x 2*pi*d. */
#define ASM_PLACE_GROWTH_PER_WRAP 0
/* D2, THE RADIUS TURN HAS NO INTERCEPT.  apl_turn_radius returns 2*pi*k*r -- a circular
 * section.  The measured turns fit T(r) = 2*pi*r + c with c = 498..692 vox on the 10x10x10 and
 * 361..536 on the champion: the section's perimeter excess, 1.6-2.7x the hop gate.  Dropping it
 * makes the radius family the WORST-FITTING anchors on both piles (kept |residual| p50 60.1 vox
 * against 19.9 for measured on the 10x; 30.1 against 5.3 on the champion), and of the candidates
 * holding both families T_measured/T_radius reads p50 1.27 / p90 2.09 with the two landing in
 * disjoint clusters 32% of the time.  A candidate one intercept short of its wrap lands on the
 * previous wrap, which is what 2,017 of 2,071 `contradiction mass` audit rejections are.
 * 0 = shipped (no intercept).  1 = add k * c from apl_fit_turn_radius's robust fit. */
#define ASM_PLACE_TURN_INTERCEPT 0
#define ASM_PLACE_TURN_C_MIN_N 24      /* charts needed before an intercept is adopted at all */
/* HOW WELL THE TURN LENGTH IS KNOWN.  When no axis table is armed, the distance in u
 * between two adjacent wraps comes from the layer stretch: T = 2*pi*d/(s-1), a ratio of
 * small differences.  On the 21x5x5 `s` sits within 4% of 1, so a 1% error in `s` is a 25%
 * error in T, and the per-component turns the estimator emits run 645, 1,290, 1,361, …,
 * 3,791, 8,506, 9,105 vox where the truth varies maybe 1.5x (2026-09-17).  The slope's
 * standard error is free from the same accumulators, inflated by the design effect
 * sqrt(hits/pairs) because one layer pair's hits are one look at the geometry, and
 * se(s-1) = se(s).  0 keeps the shipped fixed bar (|s-1| < 0.02 falls back to the curvature
 * turn); positive replaces it with this bound on se(s-1)/|s-1|, which is the same statement
 * about T's own relative error.  Reported either way in the place log and
 * stage5_components.csv.  A/B pending. */
#define ASM_STRETCH_MAX_REL_ERR 0.0
/* Layout-confirmed joins (after placement).  Two charts of different lineages
 * whose adjacent or co-located audit cells AGREE in 3-D (the same layer:
 * normal-direction separation under CONTRA_LO of the local layer distance;
 * normals aligned; the 3-D step under the cell step plus the wrap gate) over
 * at least ASM_JOIN_MIN_CELLS cells, with at most ASM_JOIN_MAX_DISAGREE of
 * their contact cells contradicting, are JOINED by a relation taken from
 * their placed poses (ASM_REL_LAYOUT).  Geometric continuity the layout shows
 * thereby becomes a decision of the stitcher, ledgered; the verdict lattice
 * joins nothing else (reviewer, 2026-09-09: raster coincidences were joining
 * lineages).  4 cells x 8 vox = the seam minimum length. */
#define ASM_JOIN_MIN_CELLS 4
/* A contact with NO contradicting cell needs only this many agreeing cells: on the
 * familiar 4x5x5 (dev48) 14 of the 23 "short" refusals had 2-3 agreeing cells, none
 * disagreeing, normal separation 0.00-0.06 vox (A/B 2026-09-09; 4 = off). */
#define ASM_JOIN_MIN_CELLS_CLEAN 2
#define ASM_JOIN_MAX_DISAGREE 0.10
#define ASM_JOIN_NORMAL_DOT 0.8
#define ASM_JOIN_STEP_SLACK 6.0
/* A claim pair AGREES up to this many slacks of in-plane step beyond the cell step (the
 * normal direction and the normals decide the layer; the plane offset is what the
 * alignment below corrects), and the alignment shift is capped at the same reach.  On the
 * familiar (dev50) pair 141-144 agreed on 8 cells and "contradicted" on 6 only because it
 * sat 12 vox off in v (A/B 2026-09-09; 1.0 = the old rule). */
#define ASM_JOIN_AGREE_REACH 2.0
/* A pair that already has a WEAK seam relation (rigidly fitting, gate-rejected) needs only
 * this many clean agreeing cells. */
#define ASM_JOIN_MIN_CELLS_WEAK 1
/* Contact evidence is also taken across a gap of up to this many empty audit cells (8 vox
 * each) to the right and below: the expected 3-D step grows with the gap, so a block placed
 * short of its neighbour measures its own offset and is pulled in by the alignment. */
#define ASM_JOIN_GAP_CELLS 3   /* 8 (64 vox) measured 2026-09-09: 52 joins instead of 36 on the familiar but edges over the gate 846 -> 1,095 and no rotation recovered */
/* The verdict lattice closes a gap of up to this many cells (du = 2 vox each) between two
 * cells of charts of ONE LINEAGE (joined directly or through other charts), in u and in v,
 * with generated cells (support 0) when the 3-D step is a sheet's: a measured join whose
 * charts stop short of touching at lattice resolution is one component, as the evidence
 * says; a gap inside one chart stays a hole.  0 = off. */
#define ASM_VERDICT_BRIDGE_CELLS 3
/* POST-PLACEMENT SEAM RE-SOLVE (2026-09-10).  A piece placed by the turn model lands tens of vox off
 * its seam neighbours, and nothing rejoined it (the layout join reaches 24 vox and aligns 12); its
 * seams are still in the run: accepted seams the cleaning dropped or the solve switched off, and the
 * WEAK / SHORT placement-only seams.  After the layout joins, every such seam between placed charts
 * whose pair now sits within ASM_READMIT_VOX and ASM_READMIT_RAD of the pose it implies is READMITTED
 * as a join, and the placed charts outside the largest lineage are re-solved over the joins with
 * that lineage fixed (AsmPose_refine).  Kept only if the contradiction after does not exceed the
 * contradiction before by more than ASM_REFINE_MAX_CONTRA_GROWTH plus ASM_REFINE_CONTRA_FLOOR vox^2
 * (the 10x's contra after placement is ~8e4 vox^2: 10% alone is 128 cells); round 2 un-readmits the
 * seams whose charts' contradiction grew; else the whole step is reverted.  MEASURED 2026-09-10 (10x10x10):
 * with the deferral on, lineages 133 -> 116 (dev84) / 122 (dev86, rotation held, 50-vox gap) while long
 * lattice edges rose 14.1k -> 22.2k and cross-wrap edges 558 -> 877 (the readmitted seams carry 42 long
 * edges per join against 24 for accepted seams); without the deferral lineages 543 -> 515 (dev85).  The
 * layout joins already merge what the deferral leaves; OFF by the champion rule, kept in-tree. */
#define ASM_REFINE_SEAMS 0
/* AsmContinuity_confirm promotes a gate-rejected relation to a join when its
 * charts share a component.  That promotion must clear the same seam bar the
 * audit applies (AsmField_seam), or the isometry and unimodality
 * gates are silently undone downstream -- and it bypassed ASM_REFINE_SEAMS,
 * which the champion rule had already switched off for exactly this effect. */
#define ASM_CONTINUITY_CONFIRM_RMS 2.0

/* The continuity measure's pass gate, in vox.  It used to be fmax(8, 4*rms)
 * with rms the relation's own relate-stage residual -- a tolerance set by the
 * error it was supposed to judge.  While relate's rms was laundered (~0.2) the
 * 4*rms term never bound and every measurement in the record was made against
 * a flat 8; once rms was honest again the term handed the WORST seams the
 * widest gates: on the familiar 4x5x5 five seams passed at 8.6-27.7 vox
 * through gates of 35-67, and 25 of 1,035 passing seams sat above the audit's
 * own 2-vox seam bar.  A flat 8 is the gate the accepted results were actually
 * measured under. */
#define ASM_CONTINUITY_GATE_VOX 8.0
/* SCALE multiplies the relation's own relate residual into the gate: 4.0 is the
 * self-referential law measured above, 0 the flat floor.  Both stay in-tree for
 * the A/B; ship what the sheet measures better. */
#define ASM_CONTINUITY_GATE_SCALE 0.0
#define ASM_CONTINUITY_GATE(rms) fmax(ASM_CONTINUITY_GATE_VOX, ASM_CONTINUITY_GATE_SCALE*(rms))

/* Restoration QP solver.  1 = Goldfarb-Idnani dual active set on one TAUCS
 * factor of H: the exact optimum of the linearised model, cost scaling with
 * the BINDING rows (src/flatten/active_set_qp.c).  0 = OSQP ADMM on the full
 * (n+m) KKT, set up and factored on every call, up to 4000 iterations, its
 * iteration-budget iterate accepted as the step -- the 2026-09-15 profile
 * showed QDLDL triangular solves at 0.98 cores for minutes per iteration on
 * 480k-coordinate levels.  A refused active-set solve falls back to OSQP. */
#define ASM_RESTORATION_ACTIVE_SET 1
/* Source-repair trials: 1 = the queued seams whose causal core is a large
 * component are restored TOGETHER, one ladder per component, and each seam
 * is then judged on its own; a batch that regresses a passing seam or moves
 * fixed context is reverted and its seams take the sequential path.  0 = one
 * whole-context ladder per seam (2026-09-16: 11 of the first 23 trials on
 * the 4x5x5 each restored the entire 973k-face primary, ~1 h apiece at three
 * closure iterations, ~4 h at twelve). */
#define ASM_SOURCE_TRIALS_BATCHED 1
#define ASM_SOURCE_TRIALS_BATCH_MIN_CHARTS 32
/* ...and a MAXIMUM on the batch's moving charts, which nothing bounded before 2026-09-19.  The
 * moving set is the union of the members' causal cores, so the more coherent the placement the
 * larger the batch: the 21x5x5, whose components are rubble, batches 70-150 charts, while the
 * 10x10x10, whose primary holds 63% of its sheet, produced a FIRST batch of 1,975 moving charts
 * and sat in one solve for over an hour.  Better placement must not mean a slower repair.  The
 * overflow simply forms the next batch, and a lone seam whose own core exceeds the cap still
 * runs by itself, so no seam becomes unreachable.  0 = no cap (the old behaviour). */
#define ASM_SOURCE_TRIALS_BATCH_MAX_CHARTS 512
#define ASM_SOURCE_TRIALS_BATCH_ROUNDS 2
/* A queued seam whose initial RMS is beyond this many vox is a placement
 * error, not a source-repair target: on the 4x5x5 (2026-09-16, 35 trials)
 * every trial that started above 59 vox failed (59, 86, 1,301, 2,035,
 * 2,037, 2,037, 2,757, 2,768) and the 1,301-vox one held the whole primary
 * for three hours; every accepted trial started below 18. */
#define ASM_SOURCE_TRIAL_MAX_RMS 32.0
/* A trial moves only the charts within this many relation hops of the
 * seam's two endpoints (0 = the whole causal core).  The causal core of a
 * seam in the primary is the primary's whole cyclic block: 278 moving
 * charts / 1.3M coordinates on the 4x5x5, and the profile of 2026-09-16
 * (36 stack samples, one busy thread) put 28% of the repair in TAUCS's
 * symbolic analysis of that matrix and 36% in the constrained step over
 * it.  A seam within reach (RMS <= ASM_SOURCE_TRIAL_MAX_RMS) closes by
 * deforming its neighbourhood inside the metric bands; the rest of the
 * sheet is collision context.  Measured A/B: see the changelog. */
#define ASM_SOURCE_TRIAL_CONTEXT_HOPS 0   /* A/B 2026-09-16 (same checkpoint, closure 3): hops 2 closed 1,042 of 1,106 seams with 14,555 overlaps, hops 0 closed 1,046 with 12,185; the audit decides, the time comes from the bounded admission */
/* The sequential path retries a failed trial with the complete source
 * component moving; only for components up to this many charts (the
 * whole primary retried is the hours the hop cap removes). */
#define ASM_SOURCE_TRIAL_EXPAND_MAX_CHARTS 64
/* apr_solve repartitions the contact tree only when at least this fraction
 * of the field's faces can move.  Every contact measurement refits the
 * boxes, so a small trial (13 charts of 700 on the 4x5x5) that skips the
 * rebuild measures the same contacts; the rebuild was 19% of the hop-capped
 * trial phase (90 samples, 2026-09-16). */
#define ASM_REPAIR_REBUILD_MIN_MOVING 0.25
/* The clearance QP (chart translations against contact slacks, OSQP) is
 * bounded: one solve may take at most this many seconds and one clearance
 * step at most the budget over its cutting-plane rounds.  2026-09-16: a
 * final-admission candidate of five charts on top of 24,738 contact pairs
 * (another wrap) held the 4x5x5 repair in ADMM for over 20 minutes; a
 * solve that cannot finish in this time is refused and the step is not
 * taken, which is what a hopeless clearance deserves. */
#define ASM_CLEARANCE_QP_TIME_LIMIT 30.0
#define ASM_CLEARANCE_QP_BUDGET 90.0
/* Compact work is bounded by elapsed time and local workspace bytes. These
 * counts now protect signed indices only, not the density of original mesh. */
#define ASM_REPAIR_PATCH_FACES 2147483647u
#define ASM_REPAIR_PATCH_FIELD_FACES 2147483647u
#define ASM_REPAIR_PATCH_COORDINATES 2147483647u
/* Per-transaction storage, excluding the reusable immutable whole sheet.
 * Includes conservative field/assembly preflight and sampled process growth. */
#define ASM_REPAIR_PATCH_BYTES ((size_t)2*1024*1024*1024)
/* Dimensionless singular-value comparison allowance. Packing subtracts large
 * encoded coordinates; a few last-place bits must not drop a whole face from
 * an area percentile. This is far below source float precision. */
#define ASM_METRIC_ROUNDOFF 1e-8
/* Fixed boundary-alignment policy. Both RMS and supported sample distances
 * use this bound in admission, repair constraints and the complete audit. */
#define ASM_SEAM_TOLERANCE_VOX 4.0
/* Automatic repair of missing neighborhoods in represented material.
 * Reserve the remainder of normal repair for present seam/contact defects. */
#define ASM_REPAIR_NEIGHBORHOOD_WORK_FRACTION .85
#define ASM_REGION_REFINE_ITERATIONS 64
#define ASM_REGION_REFINE_CONTACT_THREADS 4
/* The refinement's interior metric reserve against rigid packing round-off.
 * 0 since ASM_REPAIR_STRICT_BAND keeps changed faces inside the nominal band
 * (2026-09-23: the 1e-8 reserve refused candidates that passed every other
 * certificate -- 554 refinement targets ended on packing_metric_margin in the
 * 5 h run -- while the strict band holds the audit with 0 strict failures). */
#define ASM_REGION_REFINE_METRIC_MARGIN 0.0
#define ASM_REGION_REFINE_ATTEMPT_SEC 8.0
#define ASM_REGION_REFINE_FIRST_SEC 4.0

/* Read-only physical navigation sampling; no geometry admission policy. */
#define ASM_READING_SAMPLE_AREA 128.0
#define ASM_READING_MIN_SAMPLES 8u
#define ASM_READING_MAX_SAMPLES 256u
#define ASM_READING_AXIAL_BIN 8.0
#define ASM_READING_PHASE_BINS 1024
#define ASM_READING_CORE_RADIUS 64.0
#define ASM_READING_PHASE_RESIDUAL 0.20
#define ASM_READING_SENSE_MIN_TURNS 1.0
#define ASM_READING_SENSE_MIN_PITCH 0.25
#define ASM_READING_SENSE_MAX_PITCH 4.0
/* Presentation spacing only. Does not authorize a material continuation. */
#define ASM_READING_RIBBON_GAP 32.0
/* Give a contact-only residual an early opportunity without consuming the
 * fitting fallback's whole quantum. These bound work, not material size. */
#define ASM_REPAIR_PRE_FIT_CLEARANCE_SEC 2.0
#define ASM_REPAIR_PRE_FIT_CLEARANCE_STEPS 8
#define ASM_REPAIR_PRE_FIT_CLEARANCE_SHARE 0.5
#define ASM_REGION_REFINE_ESTIMATE_FLOOR_SEC 1.0
#define ASM_REGION_REFINE_GROWTH_SEC 5.0
/* A refinement target stops at the repair patch budget (45 s) unless its
 * last joint quantum still cut the measured violation below ..._RATIO of its
 * starting value; such a converging target may continue to ..._SEC in total.
 * Stalled targets stop exactly as before; 0 disables the extension.
 * 2026-09-23, 5 h 21x21x21 run: of the 2,560 frontier charts left at
 * target_budget_spent, 712 were still falling at their last quantum (violation
 * at a median 0.40 of the first joint value; the pass's own forecast of the
 * time still needed p25/p50/p75 12/45/105 s) and 1,847 were flat or rising.
 * Measured neutral at a 1 h budget (180 s: 60.666% against 60.753%, 2,033
 * refinement admissions against 2,092 -- the extra quanta displace other
 * targets when there is no spare time); off, untested at long budgets. */
#define ASM_REGION_REFINE_CONVERGING_SEC 0.0
/* Metric steps keep changed faces inside the nominal band.  The step guard
 * compares singular values with the audit's comparison allowance
 * (ASM_METRIC_ROUNDOFF), so a face inside [0.75, 1.25] may step to
 * 1.25 + 1e-8 and rigid packing round-off (~1e-10) then crosses the strict
 * audit bound -- the reason for the refinement's 1e-8 interior reserve, which a
 * solve with an active metric constraint cannot meet.  1: a face inside the
 * nominal band before a step may not leave it by more than its own arithmetic
 * noise (128 ulp, or the rigid-motion round-off bound); faces already outside
 * keep the non-regression rule.  2026-09-23, 21x21x21 1 h: dropping the reserve
 * gained 0.40 points (61.155% vs 60.753%) with one strict failure, a face at
 * sigma_max 1.2500000100716; with this rule and the reserve at 0: 61.145%,
 * 62,485 passing seams (61,118), 0 strict failures, 0 overlaps.  Default on,
 * with ASM_REGION_REFINE_METRIC_MARGIN 0. */
#define ASM_REPAIR_STRICT_BAND 1
/* Holes before edges, half the time.  The refinement queue surveys every
 * unsurveyed frontier target before any joint continuation, and in a large
 * region each admission exposes new edge targets, so an enclosed target (at
 * least ..._HOLE_SIDES placed required-source partners: a hole inside the
 * piece) waits forever for its joint rounds.  1: every other pick takes the
 * best surveyed, still-requeued enclosed target when one exists.
 * 2026-09-23, 5 h 21x21x21 run, holes of the five largest pieces: region 1180
 * left all 250 surveyed-and-waiting (160 never got a joint attempt), 1986
 * 140 of 180 and 1972 99 of 131; chart 78304 (six placed partners) cut its
 * violation 16.8 -> 13.5 vox in its only joint quantum and was never picked
 * again.  Measured 2026-09-23 (1 h, pherc0139_21x21x21_holes_fresh_3600):
 * 60.653% against 61.145% (-0.49 points, 61,811 passing seams against
 * 62,485).  It does fill holes -- 78304 converged 16.8 -> 0.17 vox and was
 * admitted in its 9th quantum; the five largest pieces kept 658 holes against
 * 696 -- but with the same 54,000 refinement seconds it admitted 1,905 charts
 * against 2,594: a joint quantum makes 0-3 solver iterations, so half the
 * picks spent on holes cost more edge admissions than they gain.  Off. */
#define ASM_REGION_REFINE_HOLE_SHARE 0
#define ASM_REGION_REFINE_HOLE_SIDES 3
/* Gateways before edges, half the time.  The refinement ranks targets by
 * survey-first, then their own area per forecast second; the missing area
 * BEHIND a target (its unplaced branch) only breaks ties.  2026-09-23, 5 h
 * 21x21x21 run on the new defaults: 148.0 M vox^2 (16.6% of the source) lies in
 * 23 missing groups behind <= 5 refused boundary charts; region 1180's two
 * gateways (74312, 74334) hold 6,379 charts / 76.9 M vox^2 behind them, got one
 * 4 s joint quantum each (violation cut to 0.035 and 0.028; contact down to
 * one pair of < 0.05 vox^2) and were never picked again.  1: every other pick
 * takes the target, surveyed or not, with the most missing branch area per
 * forecast second, when something lies behind it (a single-chart hole is not
 * a gateway; ASM_REGION_REFINE_HOLE_SHARE chose those and lost).  Measured
 * 2026-09-24 with the requeued-only turn (pherc0139_21x21x21_gateway_fresh_3600):
 * 62.590% against 63.291% (-0.70 points; 1,506 refinement admissions against
 * 2,324).  Region 1180's gateway 74312 did get five joint quanta and stalled at
 * a residual contact violation of 0.026 (0.081, 0.052, 0.034, 0.029, 0.026,
 * 0.026) until its budget was spent: more time does not open these walls, so the
 * turn only takes time from edge admissions.  The surveyed-or-not variant
 * above was not run.  Off. */
#define ASM_REGION_REFINE_GATEWAY_SHARE 0
#define ASM_REGION_REFINE_CONVERGING_RATIO 0.95
/* Attached holes do not create standalone pieces. Keep this independent of
 * the caller's minimum output-region area (formerly both were 20,000). */
#define ASM_REGION_REFINE_MIN_BRANCH_AREA 1.0
/* In-memory diagnostic cache; full capacity stops insertion, never evicts
 * geometry evidence or changes acceptance. Each entry is under 100 bytes. */
#define ASM_ADMISSION_FAILURE_CACHE_ENTRIES 8192
/* An admission candidate whose initial contacts with the placed sheet
 * exceed this many pairs per candidate face lies on another wrap; it is
 * refused before the whole-field solve (the same 3-D truth the discovery
 * pass's same-surface guard uses, measured in UV contacts). */
#define ASM_ADMISSION_MAX_CONTACT_RATIO 1.0
/* The same pre-solve shortcut decided on overlap AREA and the 3-D truth
 * instead of a triangle-pair count, which scales with both charts' triangle
 * sizes (a coarse CVT candidate over a 0.6-vox source-retained chart meets
 * ~40 placed triangles per face).  Each blocking pair's UV overlap area is
 * split by the 3-D gap between the two materials at the same uv spot (each
 * triangle's own uv->xyz map, so triangle size does not enter): within
 * ASM_DISCOVER_SAME_SURFACE_VOX it is the same place on the sheet (a start
 * misfit a bounded solve may clear); beyond it the placed material lies
 * elsewhere -- another wrap or a misplacement no local solve moves.  The
 * candidate is refused before the solve when that far overlap exceeds
 * ..._MAX_FAR_OVERLAP of its area (the discovery pass's measured 15%) or any
 * overlap exceeds ..._MAX_PLACED_OVERLAP.  External pairs, which carry no
 * geometry here, count as far.  0 = the pair-count ratio above.
 * 2026-09-23, 21x21x21 seam-gate run: the ratio refused 885 charts for good
 * (1.1% of the source area; start overlap p10/p50/p90 16/32/61% of the
 * candidate), and in 3-D 44% of those attempts collided with material more
 * than 8 vox away while 21% touched only their neighbours.  Measured neutral
 * 2026-09-23 (1 h budget: 58.764% against 58.770%, +22 passing seams; it moves
 * refusals between reasons without admitting more), so it stays off. */
#define ASM_ADMISSION_AREA_3D_TEST 0
#define ASM_ADMISSION_MAX_FAR_OVERLAP 0.15
#define ASM_ADMISSION_MAX_PLACED_OVERLAP 0.5
/* The seam twin of the contact ratio: with only the candidate moving, a required incident
 * seam that starts more than this many vox off (5x the 4-vox seam bound) is refused before
 * the solve, with the refusal the solve would return.  Measured 2026-09-22 on the 21x21x21's
 * largest layer-cut region (1212): of 558 solves, the 118 that started > 20 vox off
 * accepted 0 and took 504 s; 10-20 vox accepted 17 of 107; 4-6 vox 70 of 82.  0 = off. */
#define ASM_ADMISSION_MAX_START_SEAM_RMS 20.0
/* Masked ends of a solve with fixed charts.  apr_solve opens and closes with a
 * complete-field objective (energy/overlap/contacts before and after) that also
 * gates the solve on the whole field being finite and within the walk budget.
 * In a growth repair only the candidate moves, so those two walks re-measure
 * the fixed context against itself: 39% of a sampled growth worker's time
 * (30 of 76 samples, 2026-09-23, 5 h run on the memo defaults).  Their results
 * reach only reports, and no chart of any 2026-09-23 run was finally refused on
 * a walk budget.  1: with fixed charts, both use the solve's own mask (the
 * closing one is usually a memo replay) and the fixed faces are checked for
 * validity face by face; the admission certificates that follow are unchanged.
 * Measured 2026-09-24, 1 h 21x21x21 arm on the closure-first defaults
 * (pherc0139_21x21x21_masked_ends_fresh_3600): 63.666% coverage against
 * 63.291% (+0.38 points), 48,565 placed charts (+233), 66,854 passing seams
 * (+488), 2,156 pieces, zero overlap, zero strict metric failures; faster
 * growth solves left refinement 61,432 s instead of 54,204 s (2,510 refinement
 * admissions against 2,324).  Default on. */
#define ASM_REPAIR_MASKED_ENDS 1
/* Incremental replacement index of a joint refinement.  The pass keeps the
 * current versions of every chart it admitted or moved in a delta index beside
 * the immutable incumbent, and rebuilt that whole index after each admission:
 * O(changed faces) per admission, O(n^2) over a region.  Region 1180 of the
 * 21x21x21 5 h run (worker 0, 2026-09-23) spent 10,505 of its 15,623 refine
 * seconds rebuilding it (1,957 admissions, 16.7 M faces at the end) and ended
 * with 444 targets still waiting, its two wall gateways among them.
 * 1: binary-carry blocks as in the growth pass; each chart's current version
 * lives in exactly one block and queries skip the stale copies left in older
 * blocks, which are purged when a block merges or is more than half stale.
 * Query answers are those of the full rebuild (apr_overlay_incremental_control).
 * Measured 2026-09-24: worker 0 rerun alone under both builds with one shared
 * deadline (region1180_ab/): identical growth (1,696 charts, 21,569,723.873
 * vox^2), then after ~2.15 h of refinement 1,972 admissions against 1,295
 * (3,973 attempts against 2,450) -- more than the whole 5 h run's 1,957.
 * It was off for a night because that worker committed 37.9 GB against 18.0
 * GB (a 32-worker run with it reached the machine's 287.8 GB commit limit).
 * The cause was the arena, not the index: every arena committed a 64 MB chunk,
 * and each waiting continuation and index block had its own.  With
 * Arena_new_sized for those (2026-09-24) the same worker holds 11.3 GB after
 * 2.2 h of refinement with 2,020 admissions (region1180_ab/inc_sized).
 * Default on. */
#define ASM_REPAIR_OVERLAY_INCREMENTAL 1
/* Rigid residual clearance at the admission endpoint.  A refinement quantum
 * that ends within one vox^2 of admission is often never cleared: in the 5 h
 * 21x21x21 run (2026-09-23) 2,420 targets outside the three deadline-bound
 * regions ended a quantum under 1 vox^2 of blocking contact; 1,138 were
 * admitted later (median one more quantum) and 1,281 never were.  The solve's
 * contact separation is a finite penalty balanced by metric and seam forces,
 * and the single-vertex polish follows an area gradient that vanishes when one
 * triangle contains the other (zero_gradient_visits).  1: when the complete
 * certificate refuses on at most APA_RESIDUAL_PAIRS new-material pairs, the
 * single new chart is translated rigidly away from its colliders in steps of
 * 1/16 to 2 vox; each trial re-checks metric, every incident seam and the
 * complete contact certificate, and a failed search restores the UVs.
 * 2: also growth's rigid and repair attempts (frontier 2 and 3).  Few apply:
 * in that run 2,392 of the rigid growth refusals on new-material contact came
 * from the exterior probe (no local pair; the nudge sees only the local field)
 * and only 55 rigid and 112 repair growth refusals ended on 1-8 local pairs.
 * Measured 2026-09-24, 1 h 21x21x21 arm with 2 on the masked-ends defaults
 * (pherc0139_21x21x21_nudge_growth_fresh_3600): NEUTRAL, 63.665% against
 * 63.666%, 48,547 placed charts against 48,565, 66,769 passing seams against
 * 66,854, zero overlap; 58 of 770 nudges qualified (new-material refusals
 * -28, seam refusals +16).  Off. */
#define ASM_REPAIR_RESIDUAL_NUDGE 0
/* The nudge's share of a quantum: a joint solve always spends its deadline,
 * so when the nudge applies the solve stops this much earlier (only in a
 * quantum longer than twice it) and the endpoint searches within the rest;
 * past the deadline the endpoint changes nothing.  At most six certificates. */
#define ASM_REPAIR_RESIDUAL_NUDGE_SEC 1.0
/* Each admission pass attempts its candidates in the order of their fixed
 * source anchors (then area) and stops after this many seconds; the rest
 * are logged as admission_budget_exhausted.  2026-09-16: the final pass on
 * the 4x5x5 took 89 min for 3 admitted charts even with the bounded
 * clearance -- every candidate builds and solves the whole field. */
#define ASM_ADMISSION_BUDGET_SEC 600.0
/* CONTACT WALK BUDGET (2026-09-17).  The 21x5x5 repair died asking the arena
 * for 256 GiB of leaf pairs: an admission's contact tree had been built with
 * the candidate at the uv origin and refitted after the seam fit moved it
 * thousands of vox, so every leaf that mixed candidate and origin material
 * spanned the move and the walk enumerated ~2^34 leaf pairs.  A sound single
 * cover visits ~8 overlapping leaves per leaf (closed-interval boxes), a
 * double cover ~30.  The walk stops at the budget (the serial, threaded and
 * touching walks count the same sequence, so they stop at the same pair),
 * AsmContacts_measure returns -2, and the callers refuse the trial, mark the
 * audit's overlaps unmeasured or end the phase: the sheet still exports. */
/* Fixed material-contact policy: the requested 4-voxel triangle-pair SAT band
 * applies to placement, repair, workers and audits without runtime switches. */
#define ASM_MATERIAL_CONTACT_TOLERANCE_VOX 4.0
#define ASM_CONTACT_MAX_LEAF_PAIRS_PER_LEAF 64
/* REGIME-BOUND (revalidated 2026-09-22 for the 21x21x21): a full audit walks
 * ~462,000 leaf pairs per audited Mface (4x5x5 403,790; 10x10x10 462,290),
 * so the 21x21x21's ~650 audited Mfaces need ~300 M pairs, past 2^27 =
 * 134 M, and an audit stopped at its budget can never qualify. 2^29 gives
 * ~1.8x headroom. The list grows by doubling only as a walk needs it, and
 * small fields stay governed by the per-leaf term. AcHit.lp is int32 and
 * Windows long is 32-bit, so this must stay below 2^31. */
#define ASM_CONTACT_MAX_LEAF_PAIRS ((size_t)1 << 29)
/* Contact walk memo (asm_contacts.c, 2026-09-23): a masked solver walk
 * requested again with byte-identical coordinates, mask, partition, mode and
 * gradient flag replays its committed hit sequence instead of re-measuring
 * the geometry (the sampled refinement worker spent ~74% of its solver time
 * in walks, most of them at already-measured coordinates).  1 = on every
 * replay also re-measure the geometry without committing and compare the hit
 * list bit for bit; a mismatch is reported and the fresh walk is used.  A
 * diagnostic build setting, 0 in production.  Measured 2026-09-23: the verify
 * build re-measured 4,814 real replays with 0 mismatches; the 1 h 21x21x21
 * arm with the memo replays 51% of masked walks, makes 52% more joint solver
 * iterations per attempt-second, and reaches 61.841% against 61.145% (+0.70
 * points, 63,696 passing seams against 62,485, zero overlap). */
#define ASM_CONTACT_MEMO_VERIFY 0
/* The admission repartitions the trial's contact tree AFTER the seam fit has
 * transported the candidate (the cause above); 0 = the refit-only path. */
#define ASM_ADMISSION_REBUILD_AFTER_FIT 1
/* LOCAL TRIAL FIELDS (2026-09-17).  An admission candidate used to build its trial field over
 * ALL registered charts -- 21-33M vertices of metric, witnesses and BVH per candidate -- so the
 * initial pass attempted 1 of 7,070 candidates on pherc343 and 4 of 1,098 on the 21x5x5 inside
 * its 600-s budget.  The field is built over the candidate's CONTEXT instead: its own charts,
 * every partner of an incident source relation, and the registered charts whose uv box comes
 * within (the candidate's own extent + ASM_ADMISSION_CONTEXT_VOX) of those partners' box.  The
 * material the field leaves out is checked by probing the candidate's faces against the incumbent
 * whole field's tree and against this pass's earlier admissions, with the same predicate, so
 * `pairs == 0` still means what it meant.  A candidate with no registered partner to localise
 * around (a layer seed) keeps the whole field.  0 = the whole field always. */
#define ASM_ADMISSION_LOCAL_FIELD 1
#define ASM_ADMISSION_CONTEXT_VOX 256.0   /* two cubes: apr_rigid caps a step at 4 vox and 0.05 rad, twelve rounds plus clearance */
/* A candidate holding a chart above this many faces whose OWN metric fails is refused instead
 * of cold re-flattening it: measured 2026-09-17, the 21x5x5 and pherc343 spend 100-190 s per
 * candidate on 4,000-step recoveries of 45-136k-face charts that end "proposal refused" and
 * the candidate is refused anyway; the 4x5x5 recovers nothing in its admissions. */
#define ASM_ADMISSION_RECOVER_MAX_FACES 20000
/* A placed layout whose 8-vox cells carry two charts a layer apart on more
 * than this fraction of its cells is a stack, not a sheet with seams to
 * close: the repair runs its bounded admissions and skips the source-repair
 * trials and the regions (whole-field solves over a field that cannot be
 * made sound).  The pre-check logs every pile's value (stage6_repair.json:
 * stacked_fraction). */
#define ASM_REPAIR_MAX_OVERLAP_FRACTION 0.05
/* DISCOVERY, the second pass over the placement (2026-09-16, the user's
 * two-pass rule): a leftover whose placed seam partners agree on its pose is
 * placed, even onto material the ribbon already carries when that material
 * is the same surface in 3-D.  Measured on the accepted 09-13 4x5x5 layout
 * with the Python instrument that preceded this module: partner-implied
 * poses of the PLACED charts land within 0.4 vox p50 of their actual poses
 * (98% within 10 vox); the 7 charts with 2-4 agreeing sides are exactly the
 * ones the Python postfix had admitted; 7 charts whose seam pose lands on
 * material 8-100 vox away in 3-D are other wraps that an overlap-tolerant
 * rule without the 3-D guard would have stacked; 18 single-sided charts sit
 * at the crop faces (the other sides do not exist). */
#define ASM_DISCOVER 1                    /* 0 = report only */
#define ASM_DISCOVER_MIN_SIDES 2          /* agreeing quadrants an interior chart needs; a crop-face chart needs 1 */
#define ASM_DISCOVER_SOFT_MIN_SIDES 2     /* ... and when every supporting seam is gate-rejected (switched off, weak, short): unanimous from this many sides */
#define ASM_DISCOVER_ROUNDS 8             /* admitted charts become partners in the next round */
#define ASM_DISCOVER_AGREE_VOX 10.0       /* two implied poses agree when no vertex moves more than this between them */
#define ASM_DISCOVER_OVERLAP_VOX 4.0      /* a vertex overlaps placed material within this uv radius */
#define ASM_DISCOVER_MAX_OVERLAP 0.15     /* more overlap than this needs the same-surface test */
#define ASM_DISCOVER_SAME_SURFACE_VOX 6.0 /* overlapped material within this in 3-D is the same surface (pitch 9.5) */
#define ASM_DISCOVER_RIM_VOX 12.0         /* boundary vertices: placed material within this in uv must be within it in 3-D */
#define ASM_DISCOVER_MIN_RIM 0.8          /* fraction of the tested rim that must be consistent */
#define ASM_DISCOVER_EDGE_MARGIN_VOX 16.0 /* a chart this close to the pile's extent touches a crop face */
/* A restoration level ends after an accepted step the line search had to
 * shrink below this alpha.  Real steps run 1e-4..0.5; the ones below are
 * no-ops (alpha 1e-10 left the seam violation unchanged to seven digits,
 * 2026-09-15) that each cost a refused QP and its OSQP fallback, 200 s at
 * 211k coordinates, for the rest of the level's twelve iterations.  The
 * level keeps its archive either way. */
#define ASM_RESTORATION_STALL_ALPHA 1e-5
/* ... and after an accepted step that cut the seam violation by less than
 * this fraction while the energy did not fall.  Measured 2026-09-16 on a
 * 219k-coordinate level: iterations 7-12 bound 2,200-2,300 rows, took
 * 300-480 s each, and moved the violation by 0.05% at alpha 5e-4 while the
 * energy rose; healthy iterations move it by 2-5%. */
#define ASM_RESTORATION_STALL_PROGRESS 1e-3
/* A closure step whose linearised model, at its unconstrained minimiser,
 * lies more than this many times the current energy below zero is not a
 * model of anything: the PSD-projected Hessian has lost its curvature
 * there and the ridge is all that bounds the step.  Measured 2026-09-15:
 * sane steps sit at 0.1x the energy; the four pathological solves (one
 * outgrew a 2,048-row working set in 227 s, three were infeasible) had
 * OSQP values of 1e21..1e24 against an energy of 1e7, and the steps they
 * yielded were a 12x energy blow-up and three no-ops.  The level ends and
 * keeps its archive. */
#define ASM_RESTORATION_MODEL_LIMIT 1e3

#define ASM_READMIT_VOX 100.0
#define ASM_READMIT_RAD 0.25
#define ASM_REFINE_READMIT_DROPPED 1     /* accepted seams the cleaning dropped are candidates too */
#define ASM_REFINE_MAX_CONTRA_GROWTH 0.10
#define ASM_REFINE_CONTRA_FLOOR 2.0e3
#define ASM_REFINE_ROUNDS 2
#define ASM_JOIN_AFTER_REFINE 1          /* the layout joins run once more on the refined layout */
/* Layout joins also MEASURE the in-plane offset of the joined piece: at every agreeing
 * cell pair the 3-D offset between the two claims is compared with what chart a's own
 * map predicts for the lattice step, and the difference, brought back to the sheet plane
 * through the face's Jacobian, is the shift that aligns b's drawing with a's
 * continuation.  The smaller lineage of every join is shifted by the mean over its joins
 * (capped at the step slack) BEFORE the relations are taken from the poses, so the join
 * closes the seam instead of freezing its misalignment (the familiar's layout joins
 * carried 77-101 lattice edges over the wrap gate each, 2026-09-09).  0 = off (A/B). */
#define ASM_JOIN_ALIGN 1
/* The alignment is a rigid 2-D fit per moving lineage (weighted Procrustes over its agreeing
 * cell pairs and seam offsets); the rotation is capped here (radians) and the translation at
 * the agree reach. */
#define ASM_JOIN_ALIGN_ROT_MAX 0.10
/* A rotation is fitted only when the evidence spreads over at least this radius (vox) about
 * its centroid; a short contact fixes the translation alone. */
#define ASM_JOIN_ALIGN_ROT_SPREAD 60.0
/* A pair with an existing relation carrying any of these flags is never re-joined by
 * the layout.  CONTACT only: the tangency gate's verdict stands, but a join the
 * cleaning DROPPED on a witness path is re-joined when the final layout shows the
 * two charts continuous (measured on the familiar 4x5x5, 2026-09-09: pairs
 * 285-312 / 285-480 / 493-498 / 296-328 with 39 / 16 / 11 / 10 agreeing cells and
 * none disagreeing were dropped joins). */
#define ASM_JOIN_VETO_FLAGS (ASM_REL_CONTACT | ASM_REL_DROPPED | \
                             (ASM_WRAP_VETO_JOIN ? ASM_REL_CROSSWRAP : 0u))
/* Output bands: every raster writer caps (TifXYZ at FLATTEN_MAX_GRID_DIM,
 * Rawtex at 2^28 px), so sheets are emitted in fixed-width u-bands. */
#define ASM_BAND_COLS 8192

/* Strip pages of a winding-ribbon bake (strip_layout.c, sheet_strip.exe; user
 * 2026-09-29: sheets "stripped", in spiral order, with the kibble that
 * survived the 40,000 vox^2 minimum piece moved to the end).  Presentation
 * only: pixels are moved, never changed, and no geometry is touched.
 * KIBBLE: a piece under 250,000 vox^2 of covered area (~500 x 500 vox, ~4.7 mm
 * square at 9.4 um) goes to the tray.  On the 12 boxes published 2026-09-29
 * such pieces are 76% of all pieces but hold 16% of the area: the piece count
 * falls steadily from a pile of chips just above the 40,000 minimum and levels
 * off at ~0.5-2 Mvox^2, where full-height sheets carry the area (no sharper
 * valley exists in the pooled histogram).  It trays 191 of 261 pieces (23% of
 * the area) on PHerc0813 10^3 and 48 of 101 (5.6%) on PHerc0139 10^3.
 * Measured by eye on both: 100,000 left the spiral lines busy with chips,
 * 500,000 trayed medium sheets (36% of 0813's area). */
#define STRIP_KIBBLE_AREA_VOX2 250000.0
#define STRIP_PAGE_ASPECT 1.6           /* page width / height: a landscape screen */
#define STRIP_LINE_GAP_VOX 96.0         /* blank rows between lines */
#define STRIP_PIECE_GAP_VOX 48.0        /* blank columns between pieces on a line */
#define STRIP_MARGIN_VOX 96.0           /* blank border */
#define STRIP_TRAY_BREAK_LINES 3.0      /* extra line gaps before the tray */
/* Line flow: a main piece narrower than this share of a line moves whole to
 * the next line instead of being split; a split falls on the piece's thinnest
 * column within the last STRIP_SOFT_BREAK_FRACTION of the line; with less than
 * STRIP_MIN_ROOM_FRACTION of the line left, the next piece starts a new line. */
#define STRIP_WRAP_WHOLE_FRACTION 0.12
#define STRIP_SOFT_BREAK_FRACTION 0.06
#define STRIP_MIN_ROOM_FRACTION 0.05
/* Balance: no lone piece on the last spiral line before the tray.  Among line
 * widths within +-STRIP_BALANCE_SPAN of the best aspect fit (and within
 * STRIP_BALANCE_ASPECT_SLACK of its |log aspect error|), the page takes the
 * best aspect whose last spiral line is at least STRIP_BALANCE_GOOD_FILL
 * full, else the fullest.  A widening of ~5-7% pulls a widow up into the line
 * above; 0.06 slack refused it on PHerc0813 (last line 18% full) and
 * PHerc0175B (7%), 2026-09-29. */
#define STRIP_BALANCE_SPAN 0.10
#define STRIP_BALANCE_STEPS 64
#define STRIP_BALANCE_ASPECT_SLACK 0.15
#define STRIP_BALANCE_GOOD_FILL 0.5
/* sheet_strip's quick-look PNG: longest side at most this many pixels. */
#define STRIP_PREVIEW_MAX_PX 4096


/* ================================================================
 * Close-ups and the fibre tools (ink_closeup, fiber_flatten, vmesh_fiber_rigid,
 * closeup_strip_turn) and the shared modules they brought along, ported from
 * vesuvius-c in October 2026.  Only the constants this tree uses.
 * ================================================================ */

/* Native TIFF output: retain the established strip geometry and lossless
   * deflate level. Parallel encoding bounds compressed and predictor buffers
   * together by this many bytes. */
#define TIFF_OUTPUT_STRIP_BYTES (8u * 1024u * 1024u)
#define TIFF_DEFLATE_BUFFER_BYTES (128u * 1024u * 1024u)
#define TIFF_DEFLATE_LEVEL 1
/* TIFF files up to this many bytes (a load's file, a save's pixels) move between disk and memory outside the libtiff
 * lock (2026-11-04, tiff_io.c): libtiff stays serialized and reads/writes the same bytes; parallel loaders overlap
 * their disk transfers. A 128^3 cube is 2 MiB. */
#define TIFF_MEMIO_MAX_BYTES (64u * 1024u * 1024u)

/* raw_sample's resident RAW store (2026-10-25): the chunks one process reads from a raw zarr stay in memory for every
 * later cube table over the same zarr, up to this many GB; past it, chunks load into the table's arena as before.  The
 * PHerc0358 32^3 block export built 569 cube tables over one 69 GB raw zarr and each re-read and re-copied all of it
 * (20-27 s and 78 GB of arena per window). */
#define SHEET_LAYERS_RAW_RESIDENT_GB 96

/* rawtex_layers' geometry volume is written in row tiles of this many rows. */
#define SHEET_LAYERS_GEOMETRY_TILE_ROWS 1024 /* geometry scratch is bounded in both dimensions */

/* Cones (2026-10-23: "given a cone singularity, [we prefer] to cut it out to the border so that things can flatten
 * correctly"): an interior node whose 3-D angle deficit, summed with a tent kernel, reaches ASM_SOLID_CONE_RAD is a
 * cone (a saddle, deficit negative, is not: its lips would overlap).  The close-up's reparameterization cuts each cone
 * to the border (src/tools/ink_closeup_cones.inc). */
#define ASM_SOLID_CONE_RAD 0.7           /* radians of kernel-summed angle deficit: a cone (0.35 over 12 vox on the 4x5x5 gj61: 600-800
                                          * cones a round, 30-50 in a group -- the grown surface's corrugations, not crumples -- and
                                          * the biggest groups' solves refused for distortion; the selftest's cone of 0.9 rad
                                          * scores ~0.8 at its apex node) */
#define ASM_SOLID_CONE_NODE_RAD 0.1      /* a node's own deficit within a cone's window that gets a branch of the cut (the
                                          * discretization spreads a cone over its neighbouring nodes) */

/* A piece's fibre frame (asm_fibre_frame.h, 2026-10-21): its principal fibre directions go along the X and Y axes, the
 * main lengthwise fibre direction along X.  A piece is turned only when its CT texture shows a fibre cross: the 4-fold coherence
 * |m4| / w of its gradient moments at least MIN_COHERENCE over at least MIN_NODES interior nodes.  The family nearest
 * the winding direction (+u) takes +u unless the cross lies within TIE_DEG of the diagonal, where the family with
 * more fibre energy takes it (PHerc0358's crosses sit 34-39 deg from the rows). */
#define ASM_FIBRE_MIN_COHERENCE 0.05
#define ASM_FIBRE_MIN_NODES 2000u
#define ASM_FIBRE_TIE_DEG 10.0

/* ---- ink_closeup: one continuous, isometric close-up of an ink region (2026-09-29) ----------------
 * src/flatten/closeup_surface.{h,c} (fused surface + flattening), closeup_adopt.{h,c} (the reduced
 * placement: nearby charts joined by 3-D contact), ink_letters.{h,c} (letter boxes, rows, the row
 * rectification warp), src/tools/ink_closeup.c.  Regime: 8-9 um scans, 1 px = 1 vox sheets, charts of
 * 10^3-cube sheet assemblies.
 *
 * Fused surface: every observed chart pixel (the layout's own rasterisation, 1 px) is an observation;
 * nodes every GRID_PX take a Gaussian-weighted local quadric (sigma = FIT_PX / 2) of the observations
 * within FIT_PX, reweighted ROBUST_ROUNDS times by a Cauchy weight of scale ROBUST_VOX, so chart steps
 * (1-3 vox, the per-cube trim gaps) become one surface and a stray other-wrap observation
 * (>= 10 vox off) carries no weight.  Nodes with no observation within DATA_REACH_PX are FILL nodes up
 * to FILL_PX from the data (holes and borders), fitted from the data nodes within a radius of
 * 1.5 x the fill distance + FILL_FIT_MIN_PX, at most FILL_FIT_MAX_PX: a quadric continues the sheet's
 * curvature (the apron's measurement: 0.3 vox 17 px out on a radius-100 turn). */
#define CLOSEUP_GRID_PX 2.0
#define CLOSEUP_FIT_PX 8.0
#define CLOSEUP_FIT_MIN_OBS 24
#define CLOSEUP_DATA_REACH_PX 2.0
#define CLOSEUP_FILL_PX 24.0

/* gated bridging (closeup_surface, 2026-10-13): two observed blobs on one wrap by the wrap index join into one
 * component when their data lie within 2 x CLOSEUP_BRIDGE_PX of each other in the frame (the ordinary fill reach,
 * never the completed-gap reach); a blob's wrap needs this share of its data nodes' charts to agree */
#define CLOSEUP_BRIDGE_PX 24.0
#define CLOSEUP_BRIDGE_AGREE 0.6

/* ... and the two blobs must continue each other at the gap: their nearest data nodes no farther apart in 3-D than
 * CLOSEUP_BRIDGE_STRETCH x their frame distance (+ 2 vox), and within CLOSEUP_BRIDGE_NORMAL_VOX of each other's
 * tangent plane (a sheet thickness; two layers 12 vox apart never bridge, whatever the index says) */
#define CLOSEUP_BRIDGE_STRETCH 1.5
#define CLOSEUP_BRIDGE_NORMAL_VOX 4.0

/* ... the normal-offset tolerance grows with the baseline (edge normals tilt a few degrees): the larger of
 * CLOSEUP_BRIDGE_NORMAL_VOX and CLOSEUP_BRIDGE_NORMAL_SLOPE x the frame distance (9.6 vox at the 48 px reach, under
 * one layer spacing on PHerc1218) */
#define CLOSEUP_BRIDGE_NORMAL_SLOPE 0.2

/* ... capped under one layer spacing (10-14 vox on PHerc1218), so a long bridge can never step to the next layer */
#define CLOSEUP_BRIDGE_NORMAL_MAX_VOX 8.0
#define CLOSEUP_FILL_FIT_MIN_PX 12.0
#define CLOSEUP_FILL_FIT_MAX_PX 48.0

/* Optional completion of wider segmentation gaps. Only observed nodes of the nearest connected
 * piece support each quadric; the usual tangent, distance and normal gates remain in force. The
 * resulting geometry remains labelled FILL and needs CT review before an ink reading is accepted. */
#define CLOSEUP_COMPLETE_FILL_PX 160.0
#define CLOSEUP_COMPLETE_FILL_FIT_MAX_PX 320.0

/* Numerical work limits for generated-only continuation and orientation
 * restoration. These never waive the final geometry or metric gates. */
#define CLOSEUP_REBUILD_MOTION_SWEEPS 64
#define CLOSEUP_REBUILD_PROJECTION_SWEEPS 16
#define CLOSEUP_ROBUST_VOX 1.5
#define CLOSEUP_ROBUST_ROUNDS 3

/* The tear (2026-10-07; user: "Do both fixes, please, as engine level fixes"): after the fit, a node goes back to
 * no surface when an edge to a grid neighbour is longer than TEAR_RATIO x its frame length (a sheet laid out
 * isometric never stretches 3x; the PHerc1203 holes close-up bridged two charts 128 vox apart across 2 px), or
 * when it is a DATA node more than TEAR_FLOAT_VOX in 3-D from every observation within DATA_REACH_PX of it (a fit
 * pulled between two sheets floats off both).  Nodes are removed outright, never moved part-way. */
#define CLOSEUP_TEAR_RATIO 3.0
#define CLOSEUP_TEAR_FLOAT_VOX 4.0

/* Observation face gates: the review bake's UV-stretch gate, and no face with a 3-D edge above
 * MAX_EDGE3D_VOX (a bridge between sheets 12-14 vox apart). */
#define CLOSEUP_STRETCH_RATIO 2.0
#define CLOSEUP_STRETCH_FLOOR 2.0
#define CLOSEUP_OBS_MIN_SCALE 0.5
#define CLOSEUP_OBS_MAX_SCALE 2.0
#define CLOSEUP_MAX_EDGE3D_VOX 10.0

/* Isometric flattening: as-rigid-as-possible on a coarse FLAT_PX grid of the fused surface (TAUCS,
 * factor once), FLAT_ITERS local/global rounds or a relative energy change below FLAT_TOL; the fine
 * nodes take the coarse displacement bilinearly (the correction is smooth: the layout is isometric to
 * ~2% inside charts, the errors are seams and rotation drift between charts). */
#define CLOSEUP_FLAT_PX 8.0

/* Re-UV local damping retries; every accepted triangle path is certified. */
#define CLOSEUP_REUV_GUARD_PASSES 512

/* Continuous application of a fibre frame: harmonic extension plus local
 * constraint release. Each pass must release new nodes and recertify the
 * complete map and unchanged source mesh; exhaustion fails closed. */
#define FIBER_MAP_PAD_CELLS 2
#define FIBER_MAP_REPAIR_HALO_CELLS 1
#define FIBER_MAP_REPAIR_PASSES 64

/* Original-face physical UV/3-D singular-value band; existing failures must
 * not worsen on either side. These do not relax material contact tolerances. */
#define FIBER_MAP_METRIC_MIN 0.75
#define FIBER_MAP_METRIC_MAX 1.25

/* Complete continuous-map metric consensus after local constraint release.
 * These govern work/fit, never the original-face acceptance bounds. */
#define FIBER_MAP_PROJECT_SECONDS 180.0
#define FIBER_MAP_PROJECT_POLISH_SHARE 0.25 /* Reserve the final quarter for projecting a useful iterate to the same hard constraints. */
#define FIBER_MAP_PROJECT_REFINEMENT 1 /* Candidate refinement adds unknowns, never measured targets. */
#define FIBER_MAP_PROJECT_PENALTY 16.0
#define FIBER_MAP_PROJECT_INTERIOR 0.0 /* Closed source bounds: strict improvement may be incompatible across one map cell. */
#define FIBER_MAP_PROJECT_PRIOR 1e-8
#define FIBER_MAP_PROJECT_SMOOTH 1e-3
#define FIBER_MAP_PROJECT_MIN_GAIN 0.01
#define FIBER_MAP_PROJECT_STALL_REL 1e-9
#define FIBER_MAP_PROJECT_STALL_STEPS 8
#define FIBER_MAP_PROJECT_REWEIGHT_STEPS 32
#define FIBER_MAP_PROJECT_PRESSURE_GAIN 4.0
#define FIBER_MAP_PROJECT_PRESSURE_MAX 1e6
#define FIBER_MAP_PROJECT_LOG_SECONDS 1.0
#define FIBER_MAP_DIRECTION_LENGTH_WEIGHT 0.01 /* Direct alignment: soft unit-length target; hard metric bounds stay unchanged. */
#define FIBER_MAP_DIRECTION_PENALTY 1.0 /* Dimensionless proximal splitting pressure for unordered measured fiber arms. */
#define CLOSEUP_FLAT_ITERS 60
#define CLOSEUP_FLAT_TOL 1e-7

/* CT cross measurement neighborhoods are indexed in the old frame, sampled
 * in a physical tangent plane, and overlap by half their width. */
#define CLOSEUP_FIBER_PATCH_PX 64.0

/* At cosine .95 the sampling projection's condition is at most 1/.95:
 * a physical direction can rotate by at most asin((1-.95)/(1+.95)) =
 * 1.47 degrees through foreshortening. The inverse tangent lift below does
 * not apply that distortion a second time. Guard contributors and targets. */
#define CLOSEUP_FIBER_PATCH_NORMAL 0.95
#define CLOSEUP_FIBER_DIRECTION_WEIGHT 16.0

/* Independently certified rigid turns: full angular optimum, then halves. */
#define CLOSEUP_ALIGN_RIGID_ATTEMPTS 8

/* Native cut planning; independent per-tile/source raster gates remain. */
#define CLOSEUP_ALIGN_BAD_AREA_FRACTION 0.05

/* User target, 2026-10-27: accept 10 degrees; metric/material gates are separate. */
#define CLOSEUP_FIBER_RMS_DEG 10.0
#define CLOSEUP_FIBER_MIN_AREA 0.90

/* A local single-slit cone certificate may avoid an extra fan branch only
 * when every physical UV/3-D singular value is in [1/SCALE,SCALE], all raw
 * evidence is present, and the existing direction/embedding guards pass.
 * Its work budget is independent of global or diagnostic SLIM iterations. */
#define CLOSEUP_CONE_FAN_ITERS 20
#define CLOSEUP_CONE_FAN_SCALE 1.10

/* Local feasibility search only: 16,8,4. Every candidate is audited against
 * the original raw-arm objective at full strength; global SLIM stays at 16. */
#define CLOSEUP_CONE_FAN_WEIGHT_STAGES 3

/* A growth's final flattening (2026-10-15; the user on the grown candidates' "stringy exploding artifacts ... long
 * filaments shooting off into space", then "we're doing SLIM for the flatten, right?"): the coarse ARAP folded lacy
 * grown flaps over the sheet (cand4 s4: 241,656 faces in folded UV cells) and the exporter rasterised the overlaps into
 * cells hundreds of vox long. SLIM with a SCAF scaffold from the frame (CloseupSurface_flatten_slim) is injective;
 * GROW_SLIM_ITERS caps its iterations. */
#define CLOSEUP_GROW_SLIM_ITERS 40

/* The SLIM flattening's fringe (2026-10-15): on the s4 ARAP surfaces the faces within 3 grid steps of a boundary carried
 * the distortion (5.6-6.3% of them stretched beyond 2.7x, the interior 0.04-0.09%); a coarse cell the sheet covers only
 * in part was scaffold, its fine nodes carried at the frame's shape.  An empty lattice node next to the sheet now takes
 * the sheet's affine continuation (the nearest valid fine node's component, least squares over the +-1 coarse step
 * window, weights 1 / (1 + (d / step)^2)) when at least FRINGE_MIN of its nodes span FRINGE_SPREAD fine steps^2 in
 * every direction and the continuation lies within FRINGE_REACH coarse steps of the nearest node in 3-D; such a cell
 * holding any data is flattened as surface. */
#define CLOSEUP_SLIM_FRINGE_MIN 6
#define CLOSEUP_SLIM_FRINGE_SPREAD 0.2
#define CLOSEUP_SLIM_FRINGE_REACH 4.0

/* Duplicated papyrus (2026-10-15): on the s4S growths 0.6-1.4% of the nodes were FILL extrapolated over papyrus the
 * surface already held elsewhere -- within 2 vox in 3-D of a node more than 30 px away in the frame (cand5: 113,603
 * data-fill and 16,996 fill-fill pairs, 1,115 data-data) -- the same papyrus twice in the flattened sheet.  Before the
 * final flattening such a FILL node goes (CloseupSurface_dedup_fill): within DEDUP_VOX of another valid node, normals
 * within acos(DEDUP_COS), more than DEDUP_FRAME_PX apart in the frame. */
#define CLOSEUP_DEDUP_VOX 2.0
#define CLOSEUP_DEDUP_FRAME_PX 30.0
#define CLOSEUP_DEDUP_COS 0.8

/* The outward apron (2026-10-15; the user on the fibre-frame completions' striped edges: "if it's an artifact, go fix
 * it!"): the gap fill reached 150-200 px PAST the observed papyrus at the sheet's outer edges (cand2 s7FC: those edge
 * bands all FILL, DATA on one side only), cutting across the neighbouring wraps -- neighbouring strips ~10 vox apart in
 * 3-D across 6 px gaps -- so the exporter dropped its stretched cells in strips and the render showed other layers
 * between them (s7 had the same apron, less regular).  On (1): FILL stays only between observed papyrus
 * (CloseupSurface_trim_apron, reach = the fill policy's reach), in the completion and in the growth's last steps. */
#define CLOSEUP_APRON_TRIM 1

/* The reduced placement (closeup_adopt): a chart of the pool (the unfiltered layout: other pieces,
 * kibble) joins when at least ADOPT_MIN_CORR of its vertices lie within ADOPT_ON_VOX of the fused
 * surface (normal offset) with their foot on data or within ADOPT_FOOT_FILL_PX of it, their normals
 * within ADOPT_NORMAL_DEG, spanning at least ADOPT_MIN_EXTENT_PX; the 2-D rigid fit of its own UV to the
 * feet must leave at most ADOPT_RMS_PX; after placement at least ADOPT_AGREE_FRAC of its vertices that
 * land on the surface must lie within ADOPT_CONFLICT_VOX of it (another wrap runs 12-14 vox away), and
 * at least ADOPT_NEW_FRAC must land where the surface has no data (it adds papyrus).  ADOPT_ROUNDS
 * refit/adopt rounds; the pool is read within POOL_PAD_VOX of the surface's 3-D box. */
#define CLOSEUP_ADOPT_ON_VOX 2.0
#define CLOSEUP_ADOPT_FOOT_FILL_PX 8.0
#define CLOSEUP_ADOPT_MIN_CORR 32
#define CLOSEUP_ADOPT_MIN_EXTENT_PX 24.0
#define CLOSEUP_ADOPT_RMS_PX 1.5
#define CLOSEUP_ADOPT_CONFLICT_VOX 3.0
#define CLOSEUP_ADOPT_AGREE_FRAC 0.9
#define CLOSEUP_ADOPT_NORMAL_DEG 20.0
#define CLOSEUP_ADOPT_NEW_FRAC 0.05

/* The metric gate (2026-10-07; user on the PHerc1203 holes close-up: "the area marked with red circle needs
 * debugging, as it's clearly deformed/ill-defined"): a placed chart keeps ITS OWN flattening (rigid fit), so a
 * chart whose flattening squeezes or stretches part of it renders that part as streaks -- two pool ribbons
 * beside a crack, ~400 vox tall, squeezed 4-22x, became a smeared bridge across a gap.  A chart is refused when
 * faces whose own flattening stretches beyond ADOPT_METRIC_RATIO (largest singular value of the UV -> 3-D map
 * above it, or the smallest below its inverse; a degenerate UV face counts) carry more than ADOPT_METRIC_FRAC of
 * its 3-D area.  On that close-up: 2 of 41 adopted charts at 53% / 14%, the next 0.7%. */
#define CLOSEUP_ADOPT_METRIC_RATIO 2.0
#define CLOSEUP_ADOPT_METRIC_FRAC 0.05

/* Adoption continuity (2026-10-07; user: "Do both fixes, please, as engine level fixes"): on that close-up the two
 * charts were each isometric and each touched its own side of a crack, but they were placed side by side in the
 * frame (u 1493 | 1494) while their facing edges lie ~128 vox apart in 3-D, and the fused fit smeared a bridge
 * between them.  A chart's vertex that lands where the surface has no supported node is compared with the nearest
 * supported node (data, or fill within ADOPT_FOOT_FILL_PX of data) within ADOPT_CONTINUITY_PX, and with the nearest
 * claim of a chart accepted earlier in the same round: they must lie within ADOPT_CONTINUITY_SLOPE x their frame
 * distance + ADOPT_CONFLICT_VOX in 3-D.  A chart is refused (deferred against a same-round claim) when more than
 * 1 - ADOPT_AGREE_FRAC of its vertices so checked break it. */
#define CLOSEUP_ADOPT_CONTINUITY_PX 24.0
#define CLOSEUP_ADOPT_CONTINUITY_SLOPE 1.5

/* The adoption's layer gate (2026-10-15, measured on candidate 5's round s4: 127 sampled vertex pairs of ADOPTED data lay
 * ~10 vox apart across the normal and 230-240 px apart along the surface -- charts of the extension box B1's pool on two
 * neighbouring sheets, z ~10090 y ~3220 x 3040-3160, reached by two routes; the conflict and continuity gates compare a
 * chart with the surface only where it lands in the frame): a chart is refused when more than ADOPT_LAYER_FRAC of its
 * sampled vertices have surface DATA within ADOPT_LAYER_VOX across their normal (sampled at 3, 5, 7 vox either side,
 * each sample reaching 3 vox), more across than beside them, and more than 3 x their 3-D distance + ADOPT_LAYER_MARGIN_PX
 * away along the surface -- the F0 bridge's layer guard (CLOSEUP_F0_LAYER_VOX) for charts: a surface never stacks a
 * second layer onto itself. */
#define CLOSEUP_ADOPT_LAYER_VOX 10.0
#define CLOSEUP_ADOPT_LAYER_FRAC 0.05
#define CLOSEUP_ADOPT_LAYER_MARGIN_PX 24.0
#define CLOSEUP_ADOPT_ROUNDS 4

/* Room for adopted papyrus: the node grid reaches this far beyond the seed pieces' frame box (and the
 * pool is read that far beyond the fused surface's 3-D box). */
#define CLOSEUP_ADOPT_MARGIN_PX 384.0

/* The pool's near region (2026-10-13; user: "can we chunk the mesh somehow or make it so we can efficiently page
 * in?").  The search box -- the fused surface's 3-D box + search_margin -- holds most of a curved 21^3 sheet: a
 * PHerc1218 close-up of 4.7M faces read 588M pool faces, 52-83 GB per close-up.  A pool chart is now read only when
 * its 3-D box also comes within NEAR_SLACK x the grid's reach of a supported node of the fused surface (cells of
 * POOL_CELL_VOX, box metric).  The reach is the farthest node of the node grid from a supported node, in frame px:
 * adopted papyrus lands on the grid, and an isometric chart lies no farther from the sheet in 3-D than in the frame
 * (the slack covers the squeeze the metric gate admits on part of a chart).  A candidate chart's faces are clipped
 * to the search box as before; the pool's mesh is paged by its <mesh>.chartidx (mesh_chart_index.h) when present.
 * OFF (measured 2026-10-13, output/closeup_paging_ab_20261013): on both A/B close-ups the grid's reach (1,165 and
 * 1,403 px x 1.25) covered the search box, so it selected exactly the charts the box did -- no reduction -- and it is
 * untested where it would cut.  The paging alone gave byte-identical surfaces at 26.4 / 46.8 GB peak (42.0 / 70.0). */
#define CLOSEUP_POOL_NEAR_SURFACE 0
#define CLOSEUP_POOL_NEAR_SLACK 1.25
#define CLOSEUP_POOL_CELL_VOX 16.0

/* Frontier growth (ink_closeup config "grow", 2026-10-14; user: "extend candidates 1, 2, 3, 4, and 5 for pherc0211 by
 * about the same amount of material in each direction, producing a connected mesh"): from a close-up surface over a
 * target box many times its size, the pool is read again and again, each time only the charts whose 3-D box comes
 * within GROW_MARGIN_VOX of the data boundary (the DATA nodes beside a non-DATA node: where the sheet can still grow),
 * so memory follows the boundary, not the whole target box.  A read runs up to GROW_ROUNDS adoption rounds (one chart
 * of growth each: ~100-130 vox); the margin covers a chart's size beyond the boundary at its last round.  Reads stop
 * when one places nothing or after GROW_MAX_READS.  Adopted charts of pool k observe under ids first_adopted +
 * k x GROW_POOL_ID_STRIDE + their pool chart id (a pool holds fewer than STRIDE charts). */
#define CLOSEUP_GROW_MARGIN_VOX 192.0
#define CLOSEUP_GROW_ROUNDS 6
#define CLOSEUP_GROW_MAX_READS 400
#define CLOSEUP_GROW_POOL_ID_STRIDE (1 << 24)

/* The F0 bridge of a growth (closeup_f0bridge.c, grow "f0"; 2026-10-14, the PHerc0211 candidates stalled at the
 * corners of the lens around the eye, where the mesher cuts the converging sheets apart and leaves 10-30 vox gaps that
 * no chart crosses; measured at candidate 5's right corner, z 8640: a 28 vox gap, the continuing chart on the same F0
 * band beyond it, the fitted fill 4-7.5 vox off it).  A fill node beside the data snaps to the F0 run nearest along
 * its normal: within WINDOW_VOX each side, its centre within SHIFT_VOX (sheets lie 6-10 vox apart there), no thicker
 * than MAX_RUN_VOX (the PHerc0211 F0 band is 3-6 vox; touching sheets read 8-12), joined by papyrus to the node it
 * continues; RINGS rings (2 px each) per refit, never deeper than DEPTH_PX beyond the chart data, PASSES refits per
 * read; at most MAX_CUBES decoded 128^3 cubes (2 MiB each) cached. */
#define CLOSEUP_F0_WINDOW_VOX 6.0
#define CLOSEUP_F0_SHIFT_VOX 2.0
#define CLOSEUP_F0_MAX_RUN_VOX 8.0
#define CLOSEUP_F0_DEPTH_PX 64.0
#define CLOSEUP_F0_RINGS 8
#define CLOSEUP_F0_PASSES 4
#define CLOSEUP_F0_MAX_CUBES 1536

/* The bridge's duplicate-layer guard (2026-10-14, measured on candidate 1's first bridged growth: 1.9% of its sampled
 * data had another part of the same surface within 2.5 vox that lay 40+ px away along it -- two bridge fronts meeting
 * round an obstacle, or the bridge coming back over the seed): a snap within DUP_VOX of existing data or of an earlier
 * snap of the pass that lies more than 3 x their distance + DUP_MARGIN_PX away along the surface is refused.  Layers of
 * a real fold lie a papyrus thickness (3-5 vox) apart or more, so they pass. */
#define CLOSEUP_F0_DUP_VOX 3.0

/* Adaptive reads of a bridged growth (2026-10-14: candidate 5's growth spent ~230 s a read re-reading ~90,000 pool charts
 * for adoption rounds that placed nothing, while its F0 bridge kept advancing): after a read that placed no chart, the
 * next reads are bridge passes only; the pools are read again every POOL_EVERY reads, or once more before the growth
 * stops. */
#define CLOSEUP_GROW_POOL_EVERY 4

/* Measured progress ends a growth (2026-10-14: candidate 5's round s3 grew its data by +5.8, 3.5, 3.2, 2.5, 2.1, 1.6,
 * 1.0, 0.9% read after read, ~150-500 s a read, and was ended by hand with a STOP file): two reads in a row that each
 * grew the data nodes by less than MIN_GAIN of them end it, after one more read of the pools (a pool read that adopts
 * a lot keeps it going).  Config "grow" "min_gain" (0: off). */
#define CLOSEUP_GROW_MIN_GAIN 0.01
#define CLOSEUP_F0_DUP_MARGIN_PX 24.0

/* ... and its ambiguity refusal: no snap when a second F0 run lies less than AMBIG_VOX farther from the prediction than
 * the nearest one (where sheets converge the prediction cannot tell which of two touching sheets it follows; stacked
 * sheets 6-10 vox apart leave the second run 5+ vox farther). */
#define CLOSEUP_F0_AMBIG_VOX 1.5

/* ... and its layer guard (2026-10-14, measured on candidate 5's growth s3: 452 sampled vertex pairs of bridged data lay
 * 5-10 vox from other data of the same surface ALONG the normal, normals opposite, 60-560 px apart along the surface --
 * the bridge carried past the lens corner and back alongside the seed on the next layer; the duplicate guard's 3 vox do
 * not reach a layer that far): no snap with surface data (or an earlier snap of the pass) within LAYER_VOX along its
 * normal, mostly across rather than beside it, and more than 3 x their distance + DUP_MARGIN_PX away along the surface.
 * A surface never stacks a second layer onto itself: a fold back or a step onto the next wrap. */
#define CLOSEUP_F0_LAYER_VOX 10.0

/* Raster: the close-up is rendered at 1 px per vox with this margin around the surface (room for the
 * context apron, SHEET_LAYERS_APRON_PX). */
#define CLOSEUP_RASTER_MARGIN_PX 72

/* Import-only sampling normal at a retained, exactly doubled-back two-face
 * source tip. All three surrounding vertex normals must agree within 30 deg;
 * no propagation, geometry edit, or fallback for other singularities. */
#define CLOSEUP_IMPORT_NEIGHBOR_NORMAL_COS 0.8660254037844386

/* Several seed pieces (different wraps: PHerc0211's four squares) are framed one by one -- each its own
 * reflection and rotation -- and laid side by side this far apart (more than two fill reaches plus the apron's
 * context, so neither geometry nor the ink model's context crosses between pieces). */
#define CLOSEUP_PIECE_GAP_PX 192.0

/* The depth sweep (ink_closeup --render-sweep): one volume of SWEEP_DEPTH layers 1 vox apart centred on the
 * surface; the ink model's 17-layer window slid across it reads the sheet at depth offsets
 * (window start - (SWEEP_DEPTH - 17) / 2) vox: where the detector finds the ink relative to the surface. */
#define CLOSEUP_SWEEP_DEPTH 33

/* Experimental CT-only continuation audit; never an automatic admission.
 * A fixed initial normal profile and a reverse-step check limit drift. The
 * method must pass a withheld observed-surface audit before any mesh use. */
#define CLOSEUP_CTTRACK_PROFILE_N 17
#define CLOSEUP_CTTRACK_PROFILE_STEP 0.5
#define CLOSEUP_CTTRACK_PATCH_STEP 1.5
#define CLOSEUP_CTTRACK_PROFILE_RMS 6.0
#define CLOSEUP_CTTRACK_TENSOR_STEP 1.5
#define CLOSEUP_CTTRACK_AXIAL_MIN 0.5
#define CLOSEUP_CTTRACK_COHERENCE 0.35
#define CLOSEUP_CTTRACK_NORMAL_COS 0.9396926207859084
#define CLOSEUP_CTTRACK_STEP 1.0
#define CLOSEUP_CTTRACK_SEARCH_N 6
#define CLOSEUP_CTTRACK_SEARCH_STEP 0.25
#define CLOSEUP_CTTRACK_OFFSET_PRIOR 0.01
#define CLOSEUP_CTTRACK_CORR 0.90
#define CLOSEUP_CTTRACK_GAIN_MIN 0.5
#define CLOSEUP_CTTRACK_GAIN_MAX 2.0
#define CLOSEUP_CTTRACK_CYCLE 0.75
#define CLOSEUP_CTTRACK_SEED_PX 8.0
#define CLOSEUP_CTTRACK_STEPS 64
#define CLOSEUP_CTTRACK_RAW_PAD 8.0

/* Fibre-aligned re-flattening (fiber_flatten, src/flatten/fiber_frame.c; user 2026-10-15 "Do all the things" after the
 * probe: PHerc0211 line 11's 19,959 px close-up page is a 2,089 px arc by the SD2 fibre field and 30 px re-flattened
 * along the fibres; cand5's 1,946 px page 48 -> 7 px with no change in reading).  The values are the probe's that
 * measured it (PHerc0139, 2026-10-14), on 9.4 um close-up canvases at 1 node per voxel; revalidate on another node
 * pitch. */
/* 2026-10-17: sparse mapped reads reduced RAM but stalled on a spinning-disk output
 * array. The experiment stays disabled; reads use buffered chunks. */
#define ZARR_U8_MAPPED_CHUNKS      0
#define FIBER_FLATTEN_SAMPLE_PX    4      /* field samples every 4 canvas px (line 11: 3.4 M samples) ... */
#define FIBER_FLATTEN_HALF_DEPTH   8      /* ... at -8..+8 vox along the render normal (the sheet's two fibre faces) */
#define FIBER_FLATTEN_CELL_PX      8      /* the solve's grid: a node every 8 px (the field is smoothed at 12 px) */
#define FIBER_FLATTEN_SIGMA_PX     12.0   /* Gaussian on the 4-fold field z4 = sum p exp(4 i psi) */
#define FIBER_FLATTEN_EVIDENCE_REL 0.05   /* a node has fibre evidence when its smoothed weight > this x the median */
#define FIBER_FLATTEN_EPS          1e-9   /* the gauge fixes ONLY the translation: a 1e-4 spring to the old coordinates
                                           * held back every correction longer than ~1,000 px (probe v1, 2026-10-14) */
#define FIBER_FLATTEN_GAP_CELLS    6      /* cracks up to ~2 x 6 nodes wide and enclosed holes are carried as nodes ... */
#define FIBER_FLATTEN_GAP_WEIGHT   0.05   /* ... tied to the old layout this weakly (without: pieces joined by thin
                                           * bridges float apart, probe v2 lost 16% of line 11) */
#define FIBER_FLATTEN_INV_ITERS    30     /* the inverse map: quasi-Newton iterations at most ... */
#define FIBER_FLATTEN_INV_STEP     0.002  /* ... stop when a step is below this (px) ... */
#define FIBER_FLATTEN_INV_TOL      0.05   /* ... a new pixel is valid when its map residual is below this (px) */
#define FIBER_FLATTEN_PAD_CELLS    2      /* the new page's margin round the solved nodes */
#define FIBER_FLATTEN_TILE_PX      256    /* the audit's local patches (a rigid fit per patch) */
#define FIBER_FLATTEN_PROFILE_MIN  10     /* a column of the fibre-climb profile needs this many evidence nodes */

/* A close-up turned rigidly onto its strip piece's frame (closeup_strip_turn, 2026-10-21; the user: "Do it", for the
 * fibre-framed sheets, where every piece is already turned so its fibre cross lies along the axes).  The close-up's
 * own fibre estimate asked PHerc0358 bk2ff for warps of p50 50-430 px, which the reframe gate refused, and left one
 * close-up a quarter turn (92.8 deg) off its strip.  The turn is the 2-D Kabsch rotation of the close-up canvas onto
 * the strip's crop px over the box's papyrus matched in 3-D (closeup_splice.strip_matches). */
#define STRIP_TURN_MIN_MATCHES   200     /* fewer matched samples: refused (too little of the box on the close-up) */
#define STRIP_TURN_TRIM_ROUNDS   3       /* refits, each over the matches within ... */
#define STRIP_TURN_TRIM_KEEP     0.8     /* ... the best 80% of the residuals (wrong-wrap matches within MATCH_VOX) */
#define STRIP_TURN_MAX_RESIDUAL  0.25    /* refused when the rigid fit's rms residual exceeds this x the matches' rms
                                          * spread about their centre (no single turn relates the two) */
#define STRIP_TURN_CELL_PX       16      /* the written map's node pitch (any pitch is exact for a rotation) ... */
#define STRIP_TURN_PAD_CELLS     2       /* ... with this many nodes beyond the canvas on every side, so every vertex
                                          * of the close-up is interpolated bilinearly by ink_closeup --reuv */


/* ================================================================
 * tifxyz_snap (a tifxyz segment snapped onto the papyrus recto) and
 * closeup_repair (duplicate and wrong-side geometry out of a close-up),
 * ported from vesuvius-c in October 2026.
 * ================================================================ */

/* closeup_repair (src/flatten/closeup_repair.c, 2026-10-12): a close-up surface's duplicate and wrong-side geometry.
 * A DUPLICATE is stitch_audit.py's: within DUP_VOX in 3-D of a vertex more than DUP_PX away on the surface.
 * A FLAP is a connected set of observed vertices facing away from the axis, of at least FLAP_MIN_VERTS
 * vertices (~vox^2) with a mean facing (normal . unit direction to the axis) of at most -FLAP_FACING: an
 * edge-on sheet (|facing| small) stays. Fill facing away by more than FILL_FACING goes. */
#define CLOSEUP_REPAIR_DUP_VOX 2.0
#define CLOSEUP_REPAIR_DUP_PX 64.0
#define CLOSEUP_REPAIR_FLAP_MIN_VERTS 2000
#define CLOSEUP_REPAIR_FLAP_FACING 0.25
#define CLOSEUP_REPAIR_FILL_FACING 0.0

/* ---- tifxyz_snap (src/flatten/tifxyz_recto.c, 2026-10-09): a close-up's tifxyz node grid snapped onto the papyrus
 * RECTO edge read in the RAW CT.  Regime: close-ups at 1 node per voxel (9.36 um),
 * vc_render 21-layer stacks.  Measured on cand5 (cu20261009T081311Z) before any snap: the surface sits p50 0.9 vox
 * OUTWARD of the recto edge with p5..p95 -4.0..+5.1 vox and 57% of pixels more than 1.5 vox off; 35% of pixels lie
 * in the dark gap inside the band; band thickness p50 6.8 vox (p5 3.0, p95 11.6); the recto's steepest descent
 * -30 grey/vox median (p95 -7.5); the next wrap ~10 vox away along the normal; the display window 100..205 is NOT
 * the band contrast (the mean band peak is 120, the gap 89), so the band isovalue is each profile's own midpoint. */
#define TXR_SEARCH_VOX 8.0          /* profile half-length along the inward normal.  Under the inter-wrap spacing
                                     * (~10 vox) it still reaches the recto of a node sitting in the band's outer half
                                     * (cand5 with the nearest-band rule at 6 vox: 9.4% of nodes abstained with their
                                     * band in view and its recto out of reach); the nearest-band assignment keeps the
                                     * next wrap's edge from being taken */
#define TXR_SAMPLE_STEP 0.25        /* profile spacing, vox */
#define TXR_SMOOTH_SIGMA 0.75       /* Gaussian smoothing of the profile, vox (the CT's ~1 vox point spread) */
#define TXR_MIN_CONTRAST 12.0       /* grey: a band's crest must stand this far above its inward trough (its own
                                     * prominence, not a global isovalue: a brighter neighbouring wrap pushed the
                                     * profile midpoint above dim bands and sent 11% of cand5's nodes to the cap) */
#define TXR_IRLS_ROUNDS 3           /* solves per outer iteration: least squares, then Cauchy-reweighted by the
                                     * residual to that smooth field, so a stray target (noise, another band) fades
                                     * continuously instead of being capped or thresholded */
#define TXR_ROBUST_SCALE_VOX 1.0    /* the Cauchy scale of that reweighting */
#define TXR_MEDIAN_HALF 7           /* the per-node edge offsets are median-filtered over a (2 x 7 + 1)^2 window
                                     * before the solve: the measured edge follows the papyrus fibre weave (+-2 vox
                                     * streaks 8-12 px wide on cand5, the two fibre layers' faces), and the snap
                                     * must correct the surface's slow drift (patches of 50-300 px), not chase
                                     * single fibres -- the detector learned the weave as depth texture */
#define TXR_MEDIAN_MIN_SUPPORT 0.3  /* a window with fewer supported nodes (share of its valid nodes) gives none */
#define TXR_MEDIAN_HALF_SMOOTH 31   /* --smooth: a 63-node window, every TXR_MEDIAN_STRIDE_SMOOTH-th node (441 samples):
                                     * the slow drift only (cand5 offline: a 61-node median keeps p5..p95 -0.5..+1.9
                                     * vox of the per-node -3.8..+4.2), no weave at all.  The 15-node snap lost on every
                                     * candidate at every depth offset (sweep 2026-10-10 01:05): the detectors want the
                                     * mesher's smoothness, so a re-placement may only move the drift */
#define TXR_MEDIAN_STRIDE_SMOOTH 3
#define TXR_MIN_EDGE 4.0            /* grey/vox: a weaker descent supports no target (cand5: 3% of pixels) */
#define TXR_EDGE_FULL 20.0          /* grey/vox: full confidence at or above this (the cand5 p25) */
#define TXR_DATA_W 1.0              /* a supported node's weight is this x (0.35 + 0.65 confidence) */
#define TXR_ANCHOR_W 0.02           /* an unsupported valid node: a weak pull to zero displacement */
#define TXR_SMOOTH_MU 3.0           /* 4-neighbour smoothness: a smooth structure of wavelength L keeps the share
                                     * (a / (1 + a))^iters of its error, a = mu (2 pi / L)^2 / w: 10 px 16%, 6 px
                                     * 46%, 4 px 68% after 4 iterations; per-node CT edge noise (~0.2 vox) is
                                     * averaged over ~pi mu / w = 9 nodes */
#define TXR_MAX_STEP_VOX 2.0        /* per outer iteration */
#define TXR_MAX_TOTAL_VOX 7.0       /* from the input grid, under the inter-wrap spacing (at 5 vox, 19% of cand5's nodes
                                     * sat on the cap once the seam confusion was gone: their inner face is 5-7 vox in) */
#define TXR_OUTER_ITERS 6           /* measure along the moved normals again this many times at most (cand5's
                                     * mean |step| halved per iteration: 1.23, 0.57, 0.25, 0.12 vox) */
#define TXR_STEP_TOL 0.02           /* mean |step| below this ends the outer loop */
#define TXR_PCG_MAX_ITERS 500
#define TXR_PCG_TOL 1e-6            /* relative residual of the global solve */
#define TXR_MIDLINE_MIN_THICK 2.0   /* --midline: the band must be this thick (vox) ... */
#define TXR_MIDLINE_MAX_THICK 14.0  /* ... and no thicker (a thicker one is two fused wraps) */
#define TXR_RECTO_INSET_VOX 1.0     /* --inset: the surface stops this far OUTWARD of the recto edge, inside the papyrus.
                                     * The detectors were trained on mesher surfaces that sit p50 +0.9 vox outward of the
                                     * edge (cand5), and the surface put exactly ON the edge scored worse (ft-r54 AP .830
                                     * -> .793, half the ink share, the reversed control above the forward stack):
                                     * PROVISIONAL at 1.0 until the depth sweep of the snapped surface names the offset */

/* The PRIOR (tifxyz_snap, 2026-10-10; user: "constants should be determined per scroll not globally, and should be
 * computed based on some sort of useful prior like rayshooting"): long rays along the node normals read the wrap
 * structure and set the search range, the move cap, the band gate, the edge gates, the smoothing and the thickness
 * bounds per scroll; the TXR_* values above stay as the defaults and the bounds below cap what the rays may set. */
#define TXR_PRIOR_RANGE_VOX 24.0    /* ray half-length: two wraps either side at ~10 vox spacing */
#define TXR_PRIOR_STRIDE 4          /* every 4th node in both directions (cand5: 500k rays, ~10 s) */
#define TXR_PRIOR_SIGMA 0.5         /* the rays' own smoothing (light: edge widths are measured on them) */
#define TXR_PRIOR_FLOOR 6.0         /* grey: an extremum pair closer than this is noise, pruned before reading */
#define TXR_PRIOR_AIR_REL 0.25      /* a trough within this share of the ray's full contrast above its darkest sample
                                     * is a GAP (air); a higher trough is a dip inside a band (the fibre-layer seam) */
#define TXR_SEARCH_MAX_VOX 12.0     /* the rays may set the search range up to this (array bound) */
#define TXR_SIGMA_MAX 1.5           /* ... and the smoothing up to this (kernel bound) */
#define TXR_PROFILE_HALF 10         /* report: the mean CT profile at -10..+10 vox, 1 vox apart (the 21-layer stack) */
#define TXR_PROFILE_STRIDE 4        /* report: every 4th row and column */
#define TXR_DIAG_SCALE 4            /* diagnostic PNGs are downsampled by this */
#define TXR_DIAG_FULL_VOX 4.0       /* ... blue (outward) .. red (inward) saturate at +-this */

/* Whole-sheet segments (a 21^3 box's sheet blocks are 4295 x 70k nodes) run in column windows (2026-10-10):
 * cores of TXR_WINDOW_COLS columns, each measured and solved with TXR_WINDOW_HALO columns of the INPUT either side
 * and keeping its core only.  The halo carries the 63-node smooth median at stride 3 (93 columns) and the solve's
 * reach across abstaining nodes (sqrt(mu / anchor) = 12 nodes per decay length); measured equal to the whole run
 * in the cores on cand5 (tifxyz_snap --window, 2026-10-10). */
#define TXR_WINDOW_COLS 8192
#define TXR_WINDOW_HALO 256

/* ====================================================================
 * sheet_decouple (src/decouple/, 2026-11-02): search-based decoupling of
 * touching wraps in the prediction grid, between the prediction and the
 * mesh stage. REGIME: PHerc0358 at the 9 um cube grid (band thickness t_med ~4.5
 * vox, wrap pitch ~13 vox); every reach below is in voxels and must be
 * re-validated at another resolution or on an uncrushed scroll (the
 * WR_MAX_SAMPLES lesson). DC_EVIDENCE_REACH_VOX must stay below the
 * circumference of the smallest readable turn (a full turn shorter than
 * 2 x reach reads as a potential conflict).
 * ==================================================================== */
#define DC_WINDOW_CORE_CUBES        8       /* tiled run: core cubes per axis per window */
#define DC_WINDOW_HALO_CUBES        1       /* context cubes around a core */
#define DC_WINDOW_SINGLE_MAX_CUBES  12      /* a grid up to this many cubes per axis is ONE window (no stitching) */
#define DC_NORMAL_RADIUS_VOX        5       /* local PCA at medial voxels over the GEODESIC ball (foreground connected to the centre within the radius): a neighbouring wrap across a gap never enters; a diameter under the pitch */
#define DC_NORMAL_MIN_PTS           12      /* fewer foreground voxels in the ball: no normal */
#define DC_NORMAL_RADIUS_RIM_VOX    7       /* a medial voxel whose ball is cut (a rim, under DC_NONPLANAR_MIN_FILL full) is refitted at this radius: the half ball's in-plane variance then beats the band's thickness variance */
#define DC_NORMAL_FILL_RADIUS_VOX   5       /* a medial voxel still without a plane takes the mean normal of the planar medial voxels within this */
#define DC_NONPLANAR_MIN_FILL       0.6     /* the non-planar (junction) flag needs a ball at least this full (pi r^2 t voxels): a rim's half ball is not a fork */
#define DC_JUNCTION_PLANARITY_MIN   0.45    /* lambda_min / lambda_mid above this, in a full ball, flags a fork or crossing (a band reads ~0.3, a 45-degree fork ~0.6, a fold of radius 10 ~0.35) */
#define DC_MEDIAL_MIN_D2            4       /* a medial voxel needs squared EDT >= this (distance 2): the d2 = 1 plateaus along a band's rim are not medial */
#define DC_PLANARITY_MAX            0.7     /* lambda_min / lambda_mid above this: the normal is not trusted (a half ball at a band end reads ~0.57; a junction or a merged band reads >= 1) */
#define DC_MERGE_RATIO              1.6     /* MERGED where the inscribed sphere exceeds this x t_med / 2 */
#define DC_THICK_DILATE_EXTRA       1       /* merged set = deep voxels dilated by t_med/2 + this */
#define DC_JUNCTION_METHOD          0       /* 0: 2-D skeleton branch points (crossing number >= 3) per slice in three directions with slice support; 1: clusters of non-planar medial voxels (3-D PCA) -- measured 2026-11-02: cannot tell a 45-degree fork (0.58) from a fold of radius 8 (0.5), kept for reference */
#define DC_JUNCTION_CLUSTER_RADIUS  4       /* method 1: a non-planar medial voxel counts with this many ... */
#define DC_JUNCTION_MIN_CLUSTER     12      /* ... non-planar medial neighbours within that radius (a fork is a line; noise is a point) */
#define DC_BRIDGE_STRIDE            2       /* contact bridges: every n-th medial voxel probes along its normal */
#define DC_BRIDGE_MAX_D_VOX         16      /* a layer met within this along the normal (after a gap) is tested for a bridge */
#define DC_BRIDGE_PATH_FACTOR       4.0     /* the bridge must be reachable within this x the normal distance in hops through the foreground (hops overestimate a diagonal path by up to sqrt 3) ... */
#define DC_BRIDGE_NORMAL_COS        0.5     /* ... over voxels whose normal stays within 60 degrees of the probe's (a fold's apex turns 90 degrees: never a bridge) */
#define DC_BRIDGE_COARSE            1       /* > 1: probe coarse to fine -- every this-many-th probe first, the rest only near the bridges those found (1: every probe, one pass) */
#define DC_BRIDGE_REFINE_VOX        32      /* ... the rest probe within this of a coarse probe that found a bridge (in 16^3-voxel blocks) */
#define DC_JUNCTION_SPUR_PX         8       /* 2-D skeleton spurs shorter than this are pruned before junctions count */
#define DC_JUNCTION_SUPPORT_SLICES  3       /* a junction needs support in this many consecutive slices */
#define DC_JUNCTION_SUPPORT_PX      3       /* ... within this in-plane distance */
#define DC_JUNCTION_NORMAL_MAX      0.5     /* |n . slice axis| above this: the sheet lies in the slice, no junction read */
#define DC_JUNCTION_DILATE_EXTRA    2       /* junction set = junction voxels dilated by t_med/2 + this */
#define DC_TANGLE_DILATE_VOX        2       /* the collar between a region and its clean segments */
#define DC_SEG_MIN_VOX              150     /* smaller clean components are returned to the tangled set */
#define DC_SKIN_MAX_VOX             2000    /* a segment this small that reaches < DC_PORT_MIN_REACH_VOX from every region it touches is skin */
#define DC_PORT_MIN_CONTACT         3       /* 6-adjacent contact voxels for a port */
#define DC_PORT_MIN_REACH_VOX       8       /* the segment must reach this far beyond the region's box */
#define DC_PORT_FIT_RADIUS_VOX      12      /* the port frame is fitted on the segment's medial voxels within this of the contact */
#define DC_SIDE_GAP_DEG             60      /* ports more than this apart in azimuth about the region normal are on different sides */
#define DC_OBLIQUE_DEG              60      /* a port whose normal is further than this from the region normal is oblique */
#define DC_REGION_MAX_PORTS         6       /* beyond this a region takes the greedy matching (too_complex) */
#define DC_REGION_MAX_MATCHINGS     256
#define DC_SCORE_W_TANGENT          0.4
#define DC_SCORE_W_NORMAL           0.2
#define DC_SCORE_W_OFFSET           0.3
#define DC_SCORE_W_THICK            0.1
#define DC_SCORE_OFFSET_SIGMA_VOX   2.5
#define DC_SCORE_MIN                0.0     /* a port pair scoring below this is not a candidate edge */
#define DC_END_PENALTY              0.5     /* per unmatched port (not for ports cut by unknown data) */
#define DC_VIOLATION_PENALTY        10.0    /* per conflicting node of the layer-potential graph */
#define DC_SOFT_VIOLATION_WEIGHT    0.25
#define DC_STACK_PROBE_MIN_VOX      3       /* probes along the normal start here (as the assembler's layer probe) */
#define DC_STACK_PROBE_MAX_PITCHES  1.5
#define DC_PITCH_FALLBACK_VOX       13.0
#define DC_STACK_NORMAL_COS         0.6
#define DC_STACK_MIN_HITS           5
#define DC_STACK_SAMPLE_STRIDE      4       /* every n-th medial voxel launches probes */
#define DC_STACK_SIGN_AGREE         0.8     /* majority needed for a hard pair's sign and order */
#define DC_EVIDENCE_REACH_VOX       64      /* measured 2026-11-02 on C4 at 256: the walks crossed whole networked segments and every pairing read 50+ conflicts; the order evidence of a fork is local */
#define DC_EXACT_MAX_STATES         4096
#define DC_SLS_MOVES_PER_REGION     50
#define DC_SLS_RESTARTS             4
#define DC_SLS_T0                   1.0
#define DC_SLS_T1                   0.01
#define DC_SEED                     0x5EED0358u
#define DC_END_STUB_VOX             4       /* an ending port keeps this much of the region as its stub */
#define DC_CONTACT_SPLIT_DEG        45      /* adjacent contact voxels whose normals differ by more than this start separate contacts
                                             * (the skin pass only since the shell ports; measured 2026-11-02: parallel bands keep one normal) */
#define DC_PORT_SHELL_IN_VOX        4       /* a PORT is one branch of the sheet around a region: a 26-connected piece of the segment     */
#define DC_PORT_SHELL_OUT_VOX       6       /* voxels this many hops (in .. out) out from the region; at the region they all touch       */
#define DC_END_MOAT_VOX             2       /* beyond the stub of an ending port in a region with lanes, this much of the region is
                                             * erased: the ended arm is cut from the lane even when both are one sheet (the arms of a
                                             * fork are mostly one clean segment, measured C4 2026-11-02), so the mesher cannot join through */
#define DC_ERASE_UNMATCHED_LANE     0       /* 1: erase an ending sheet's lane inside a merged region; 0: it goes to the continuing sheets */
#define DC_ENDED_REGION_GAP         1       /* 1: in a region without lanes whose ending ports belong to two or more sheets, every port keeps
                                             * its DC_END_STUB_VOX stub and the rest is erased, so ended sheets never meet edge to edge (the
                                             * assembler joined such ends as a skip: C4 v1d, 2026-11-02); 0: the nearest port takes it all */
#define DC_ENDED_MERGED_LANES       0       /* 1: in a MERGED (thick) region where two or more sheets end, each ending port keeps its own
                                             * layer of the band to the region's end (lanes by the ports' stacking coordinates, through-
                                             * thickness), so the material stays and the ends are stacked, not face to face; 0: the gap.
                                             * MEASURED C4 2026-11-02 (v1g vs v1f): lanes 2435 pieces / top-19 39.0% / fused 71 against
                                             * the gap's 2264 / 40.5% / 67 (base 2392 / 37.9% / 76); the largest piece flat in all -> 0 */
#define DC_ENDED_LANE_MIN_SEP       0.6     /* x t_med: port lanes of different sheets closer than this in s are the same layer -> the gap */
#define DC_LAYERS_ENABLE            1       /* cut the clean segments into layers (dc_layers: a multicut of the patch graph) */
#define DC_LAYERS_W_INTRA           1.0     /* attraction of an intra edge per voxel face shared across the cell face */
#define DC_LAYERS_REPULSE           5.0     /* repulsion of a hard stacked pair per probe hit (C4 probe 2026-11-02: 1 / 5 / 20 / 100 ->
                                             * intra cut 1.0 / 1.4 / 3.1 / 6.2%, stacks left inside a sheet 2345 / 1925 / 1095 / 67) */
#define DC_MAX_COLOURS              255
#define DC_TILE_CLASS_COLOURS       31      /* a tiled run's colours per tile parity class (8 classes x 31 <= 255): neighbouring tiles
                                             * never share a colour value, so the mesher's halo cannot join two tiles' sheets */
/* The stitch (dc_stitch, 2026-11-03): one colour per sheet across TILE faces. The 10^3 A/B (PHerc0358, 8^3-cube tiles vs
 * the single window) lost the largest piece 2.126M -> 1.502M and gained 1,282 cube-face breaks: the disjoint colour classes
 * split every sheet at a tile face. */
#define DC_STITCH_MIN_OVERLAP_FRAC  0.5     /* two components across a tile face are one sheet when each is the other's best partner
                                             * and their face-adjacent voxel pairs cover at least this of the smaller one's cross-section
                                             * on that face (a sheet passing straight through covers ~1; a touch at an edge, little) */
#define DC_STITCH_CONTACT_VOX       2       /* components of DIFFERENT colours within this (Chebyshev, voxels) are in contact: never one
                                             * sheet, always different colours (the paint's reach: 26-adjacency + stacked within 2 vox) */

/* ---- the strip by turn and angle (src/flatten/strip_unroll.h, 2026-12-29) ----
 * Measured on PHerc0139, 42^3 cubes: with these the two sides of a contact that meets at the same turn, neither piece parked,
 * lie 23 px apart in the median, 94% of them within 100 px (docs/PLACEMENT.md). */
#define UNROLL_STEPS_PER_TURN 48        /* nodes of the common frame per turn: 60 to 290 px */
#define UNROLL_NODE_HEIGHT_VOX 384.0    /* and one every this many voxels of height */
#define UNROLL_CELL_POINTS_MAX 20.0     /* points of one piece in one quarter cell count at most this often */
#define UNROLL_LENGTH_WEIGHT 1e-2       /* one step along the sheet = the expected one: points and contacts outweigh it a
                                         * thousandfold, only empty stretches feel it.  With the bend it lets the slope at the
                                         * rim of the papyrus reach sqrt(bend / length) = 3 nodes into an empty stretch; at 4e-4 it
                                         * was 15, and one crooked crumb shortened half a turn from 6,400 to 3,000 px */
#define UNROLL_BEND_WEIGHT 9e-2         /* second difference of the frame along the sheet */
#define UNROLL_SHEAR_WEIGHT 2.25e-2     /* difference of the frame down the sheet */
#define UNROLL_LEVEL_WEIGHT 2.5e-3      /* scan height level on the strip */
#define UNROLL_CONTACT_POINTS 60.0      /* contact samples that weigh as much as one point ... */
#define UNROLL_CONTACT_MAX 3000.0       /* ... counted up to this many a pair */
#define UNROLL_CONTACT_SPREAD_PX 30.0   /* a contact whose own offset varies by this much weighs half */
#define UNROLL_CONTACT_SOFT_PX 40.0     /* a contact this far off after the fit weighs half in the next round */
#define UNROLL_POINT_SOFT_PX 150.0      /* a point this far from the frame likewise */
#define UNROLL_FAR_PX 1200.0             /* what a point far off counts in a mean misfit */
#define UNROLL_UPRIGHT_POINTS 12.0      /* a piece's own scan height tells how it is turned from this many points ... */
#define UNROLL_UPRIGHT_SLOPE 0.5        /* ... when height changes at least this much a px ... */
#define UNROLL_UPRIGHT_REST 0.35        /* ... and a plane leaves at most this share of its spread */
#define UNROLL_TURN_START_DEG 25.0      /* turned further than this against its own height (natural tilt: 90% within 10 deg),
                                         * a piece is set upright before the fit */
#define UNROLL_TURN_GAIN_PX 30.0        /* a further turn is applied when it brings the points this much closer */
#define UNROLL_TURN_ROUNDS 6
#define UNROLL_CELL_PX 8                /* scale of the overlap, gap and parking decisions */
#define UNROLL_HIDDEN_MAX 0.35          /* a piece more than this under larger ones is parked below the strip */
#define UNROLL_EMPTY_MAX_PX 8192        /* longest stretch without papyrus shown at its true length: the empty half of the
                                         * outermost turns (about 7,000 px) still is */
#define UNROLL_ROW_REACH_PX 8000        /* a row may break this far from its even share, where the least papyrus is */
#define UNROLL_BAND_GAP_PX 256          /* between the bottom of the roll and the parked pieces */
#define UNROLL_ROW_MARGIN_PX 64          /* the highest papyrus lies this far below the top of a row, less where the lowest needs the room */
#define UNROLL_ROW_SPACE_PX 2           /* black lines between two rows of the page */
#define PLAN_TILE 512                   /* tile side of the pages and of their owner page */
#define UNROLL_SOFT_START 16.0          /* both limits start this many times wider and halve every round */
#define UNROLL_SHAPE_FADE 0.85          /* what a turn further away counts for the length of an empty stretch */
#define UNROLL_SHAPE_TRUST 20.0         /* points that weigh as much as the shape over all turns, or as the circle */
#define UNROLL_DONE_SHARE 1e-5          /* done when a round lowers the cost by less than this share ... */
#define UNROLL_ROUNDS_MAX 200           /* ... the report says when this many rounds did not get there */

/* Turn numbers of the pieces of a wound sheet (flatten/roll_turns.h).  Chosen on PHerc0139, 42^3 cubes, without outside data:
 * by contacts and joins left out of the fit, and by bundles of the fibres our own model finds in the scan, which run from
 * piece to piece and were not given to it.  Twice or half of each changes either measure by a point or two.
 * TIGHT, NEVER: by the likeness of the fibres across gaps, which the fit did not see, and by pairs of pieces with a third layer
 * between them.  FACING: by that likeness too: it speaks for nine in ten joins with nothing against them, for six in ten at
 * 0.3 cells, for less than half from 0.6 on. */
#define ROLL_TURNS_CELLS 16.0           /* one cell: a piece inside one of this many parts of a turn ... */
#define ROLL_TURNS_CELL_VOX 256.0       /* ... and this many voxels of height */
#define ROLL_TURNS_CELL_RAYS 1024.0     /* rays through a whole cell: 256 to a sixteenth of a turn, 4 heights */
#define ROLL_TURNS_WRONG 0.1            /* chance that a cell lies one layer off its piece's number: half of it for a turn too many */
#define ROLL_TURNS_TIGHT 0.001          /* ... but this for two layers on one turn: papyrus cannot do that, only a fault of the mesh */
#define ROLL_TURNS_NEVER 0.001          /* chance left to any number of turns */
#define ROLL_TURNS_LEAST 0.05           /* a tie that would cost less is left out */
#define ROLL_TURNS_JOIN_CAP 4.0         /* most that the open joins between two cells weigh */
#define ROLL_TURNS_FACING 0.25          /* a join counts half when so many cells of rays around it speak against it */
#define ROLL_TURNS_CUT 4.0              /* price of a change of number inside a piece for every CELL_VOX of mesh cut (nats): 2 cuts
                                         * 0.9% of the mesh between cells, 4 0.4%, 8 0.1%; the turns come out alike */
#define ROLL_TURNS_HOLD_AREA 1.086e8    /* voxels^2 (100 cm2 at 9.596 um): pieces from this size on keep the layout's number */
#define ROLL_TURNS_HOLD 1e5f            /* price of moving one */
#define ROLL_TURNS_WIDE_RAYS 256.0f     /* contacts in the report: at least so many rays ... */
#define ROLL_TURNS_SURE 0.9f            /* ... and so sure to be one turn */
#define ROLL_TURNS_FIRST_STEP 16
#define ROLL_TURNS_ROUNDS 40
#define ROLL_TURNS_CUTS_MAX 100000      /* work limit; reaching it is an error, not a result */

/* Very large tiled pages (common/tile_pyramid.h). */
#define TILE_PYRAMID_THREADS 16
#define TILE_PYRAMID_DEFLATE_LEVEL 1    /* fastest: a page of a whole roll is several gigabytes */

#endif
