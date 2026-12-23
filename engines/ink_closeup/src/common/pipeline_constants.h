#ifndef PIPELINE_CONSTANTS_INCLUDED
#define PIPELINE_CONSTANTS_INCLUDED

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

/* Pre-Step 0 — Voxel denoise (tunnel removal) */
#define TUNNEL_GAP_FILL_THRESH   4   /* min 6-conn FG neighbors to fill BG voxel */
#define TUNNEL_GAP_FILL_ITERS   10   /* max gap-fill passes */
#define TUNNEL_BG_CC_MAX        27   /* max BG CC size to fill (26-conn) */
#define MORPH_CLOSE_ITERS        3   /* multi-pass morph close iterations */
#define SIMPLE_FILL_MIN_FG       4   /* min FG 6-conn neighbors to be candidate */
/* CT-weighted LOP/MLS (experiment, armed by VES_CT_WEIGHTED_LOP=1): the
 * voxel-centre cloud is weighted by raw-CT brightness inside the predicted
 * shell so the projected surface sits on the papyrus centre instead of the
 * shell's own midsurface (measured 2026-09-03: 57% of ribbon vertices sit in
 * the dark gap 2.5 vox inside the sheet, only 20-28% within 1 vox of the
 * sheet centre).  w = FLOOR + (1-FLOOR) * clamp((raw-LO)/(HI-LO), 0, 1)^GAMMA. */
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

/* Pre-Step 0 — 2D prediction gap fixup (src/fixup/, tool src/tools/pred_fixup.c).
 * Closes visible per-z-plane gaps in the binary prediction by matching skeleton
 * endpoints (greedy stable matching on one symmetric score + crossing bans,
 * per the MATCHING_ANALYSIS.md post-mortem of the 2026-05 prototype) and
 * painting cubic-Bezier joins, with cross-plane ConnectionTrack consistency.
 * ADDITIVE ONLY: never erases prediction foreground.
 * Reach respects the wrap-safety envelope (2*BRIDGE_RHO_MAX = 6 <
 * CUT_GAP_DEPTH = 7; observed inter-wrap spacing tightens to 2-3 vox near the
 * core). The prototype's drifted MAX_GAP_DIST = 250-320 px is deliberately
 * NOT adopted. Calibrated on PHerc0139-4x5x5 (pitch 9.5, umbilicus 3405,2878). */
#define FIXUP_REACH_SAFE_PX      6.0f  /* joins <= this: standard gates only (== 2*BRIDGE_RHO_MAX) */
#define FIXUP_REACH_MAX_PX      21.0f  /* hard cap for the far tier, set by the MEASURED 2.4um
                                        * dose-response (2026-08-18, 597 decided joins): connected
                                        * 98.6% at d<=6, 97.0% at 6-10, ~85% plateau 10-21, then a
                                        * CLIFF to 51.2% in (21,24] — beyond ~2 wrap pitches a
                                        * persistent "gap" is usually a persistent real fray, and
                                        * L0 continuity there is partial-volume illusion (the
                                        * z=4377 d=23.4 poster join itself read SEPARATE at hi-res).
                                        * Support does NOT rescue long joins (76-81% at any level).
                                        * Wrap safety comes from the RADIAL gate, not this cap:
                                        * |dr|<=4 forbids cross-wrap joins at any reach. Unarmed
                                        * (no umbilicus) runs stay evidence-gated instead. */
#define FIXUP_RADIAL_DR_MAX      3.0f  /* max |r_a - r_b| from the umbilicus. Was 4.0; tightened
                                        * after the run3 mesh A/B showed ONE full-turn fusion at
                                        * (z4803,y3589,x2963) seeded by a join track with dr~3.3 —
                                        * near-limit radial steps chain across delamination stacks
                                        * (|dw|~0.35/join) until the weld walks a full turn. Hi-res
                                        * precision is flat in dr (87-90% at 2.5-4.0), so the cap
                                        * is a topology dial, not an accuracy dial. */
#define FIXUP_MERGER_MARGIN      2     /* third-CC clearance (px) along the painted path */
#define FIXUP_PAINT_RADIUS       1     /* disk radius of the painted join stroke */
#define FIXUP_MIN_SUPPORT        3     /* a join's ConnectionTrack must recur in >= this many
                                        * planes (mirrors skeleton_stack junction_tube_min_planes) */
#define FIXUP_PRUNE_LEN          5     /* skeleton spur branches shorter than this are pruned */
#define FIXUP_MIN_CURVE_PX       8     /* endpoints on skeleton CCs smaller than this are dropped */
#define FIXUP_TANGENT_WALK       8     /* skeleton px walked for the outward tangent. Short on
                                        * purpose: the walk-chord tilts inward by walk/(2r) rad
                                        * on curvature radius r — 12px rejected real gaps at
                                        * bends (measured on 4x5x5 z04353/z04354) */
#define FIXUP_CURV_WALK         24     /* skeleton px walked for the turning-angle estimate */
#define FIXUP_MIN_SCORE          0.30f /* score floor for a FINAL-round candidate pair */
#define FIXUP_MIN_SCORE_PROV     0.22f /* round-1 (provisional) floor: long gaps must be able to
                                        * seed ConnectionTracks or the track term can never rescue
                                        * them in round 2 (round-1 joins are never painted) */
#define FIXUP_DIST_SIGMA        10.0f  /* Gaussian distance falloff (px). 6 crushed d>=14 below the
                                        * floor before the track term could speak (measured: the
                                        * z4372-4382 track decayed 0.58 -> 0.39 over d 5 -> 12) */
#define FIXUP_FACING_MIN_COS     0.866f/* far tier: both tangents within 30 deg of the partner.
                                        * Cross-wrap diagonal pairs this admits are killed by the
                                        * radial gate (armed on 0139) + merger + support */
#define FIXUP_FACING_MIN_COS_NEAR 0.707f /* safe tier (d <= reach_safe): 45 deg. Walk-estimated
                                        * tangents at hooks/bends are noisy at 4px gaps; the short
                                        * chord + radial + merger + support gates carry safety
                                        * (measured refusal: z4374-76 (3471,2853) d=4.2 hook) */
#define FIXUP_OPPOSE_MAX_DOT    -0.40f /* far tier: tangents anti-parallel-ish, dot(tanA,tanB) <= this */
#define FIXUP_OPPOSE_MAX_DOT_NEAR 0.0f /* safe tier: consistent with the 45-deg facing gate */
/* Thin-neck bridge SCAN (cross-wrap prediction welds — "lumpy joined to
 * bumpy by one pixel"). Detection is always on and reported; CUTTING is
 * opt-in (--cut-bridges) and only ever touches radial-certified, persistent
 * necks, because it breaks the additive-only contract. */
#define FIXUP_BRIDGE_MAX_WIDTH   1.9f  /* max chamfer half-width (px) along a neck (<= ~3px band) */
#define FIXUP_BRIDGE_MAX_LEN    12     /* max neck run length (skeleton px) */
#define FIXUP_BRIDGE_END_WIDTH   2.4f  /* both ends must open into material at least this thick */
#define FIXUP_BRIDGE_MIN_DR      2.0f  /* radial offset across the neck (cross-wrap certificate);
                                        * near-core wraps compress to 2-3 px so the bar sits low */
#define FIXUP_BRIDGE_RADIAL_DOT  0.60f /* neck direction must be mostly radial */
#define FIXUP_BRIDGE_MIN_SUPPORT 3     /* persistence across planes before a bridge is certified */
#define FIXUP_MAX_ARC_RATIO      1.15f /* Bezier arc/chord cap (curvature sanity) */
#define FIXUP_ADJ_CORRIDOR       4     /* corridor dilation (px) for the local adjacent-plane flood */
#define FIXUP_ADJ_SEED_R         2     /* endpoint seed radius in the adjacent plane */
#define FIXUP_ADJ_MIN_EVIDENCE   0.5f  /* s_adj >= this counts as evidence for the far reach tier */
#define FIXUP_CROSS_CHECK_RANGE  2     /* z +/- planes for the cross-sheet corridor check */
#define FIXUP_BORDER_EXCLUDE     2     /* endpoints within this of plane/absent border: unmatchable */
#define FIXUP_W_DIST             0.30f /* symmetric score weights (sum 1.0 incl. W_TRACK) */
#define FIXUP_W_DIR              0.30f
#define FIXUP_W_ADJ              0.15f
#define FIXUP_W_TRACK            0.25f /* contributes 0 in round 1 (no tracks yet) */
#define FIXUP_TRACK_SPATIAL      8.0f  /* endpoint-track association radius (px) */
#define FIXUP_TRACK_GAP_TOL     10     /* max plane gap before an endpoint track goes stale */
#define FIXUP_TRACK_BOOST_STRONG 0.85f /* s_track: conf >= CONF_STRONG and confirmed >= MIN_SUPPORT */
#define FIXUP_TRACK_BOOST_MOD    0.50f /* s_track: conf >= CONF_MOD */
#define FIXUP_TRACK_ANTI        -0.30f /* s_track: either endpoint's best conn is a DIFFERENT track */
#define FIXUP_TRACK_CONF_STRONG  0.70f
#define FIXUP_TRACK_CONF_MOD     0.40f
#define FIXUP_MAX_EPS_PER_PLANE  4096  /* hard cap; a plane beyond this is left untouched */

/* Step 0 */
#define MIN_CC_SIZE          500    /* voxels - discard smaller components. Also
                                     * the "empty garbage" floor: a cube whose
                                     * LARGEST 6-conn component is below this can
                                     * never mesh, so pred_reject rejects it
                                     * pre-spawn (sibling of the solid-slab reject)
                                     * rather than mesh to a guaranteed empty FAIL. */
#define MAX_COMPONENTS        20    /* keep top N by size */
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
/* The crack bridge of record (src/flatten/tifxyz_bridge.h; the user, 2026-11-02: "for the remaining cracks we should
 * adopt whatever standard growpatch used to patch cracks and be done with it", "and patch this into the close-up mode
 * too!"): every hole the sheet encloses is bridged with the sheet's harmonic continuation, and an open gap when it lies
 * in the closing of the sheet by this radius (vox): one GrowPatch step (the PHerc0306B winners' step_size 20), so
 * notches and bays narrower than two steps.  vmesh_tifxyz bridges by default (--no-bridge turns it off). */
#define TIFXYZ_BRIDGE_CLOSE_VOX  20.0f
/* A UV-neighbour is not necessarily a physical neighbour (PHerc0358 z10065,
 * 2026-11-18: a 7-pixel gap interpolated between banks 1300 vox apart).
 * This deliberately loose format guard rejects catastrophic connectivity,
 * not ordinary metric distortion. Scale it with the grid's voxel spacing. */
#define TIFXYZ_MAX_GRID_STRETCH 20.0
/* A crack bridge never joins shores that OVERLAP (the user, 2026-11-19, on the folded bridges of PHerc0358's close-ups:
 * every one cut on the CT joined two layers, the fold being the fill turning back to reach the other layer: "Leave them
 * open").  Along a grid row or column run of bridge candidates, when the far shore lies BEHIND the near one along the
 * shores' own grid direction by more than the material-contact bound, any fill joining them turns over: the run starts
 * a slit, which takes in the neighbouring runs whose shores overlap at all, so the whole stretch where the shores pass
 * each other stays open (the rest of the bridge is solved again without it).  The bound is the shared 4-vox contact
 * constant (user 2026-09-21); a crack that opens forward, or whose shores overlap within it everywhere, is bridged as
 * before.  The shores' grid direction is the sum of the sheet's own sheet-to-sheet differences along the line within
 * TIFXYZ_BRIDGE_TANGENT_CELLS cells of the shore cell.  (Export record vmesh_tifxyz_20261119_overlap_9f556ded.) */
#define TIFXYZ_BRIDGE_OVERLAP_VOX    ASM_MATERIAL_CONTACT_TOLERANCE_VOX
#define TIFXYZ_BRIDGE_TANGENT_CELLS  2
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
#define QS_METRIC_SOURCE_WEIGHT 0.25
#define QS_METRIC_FILL_WEIGHT   0.0025
#define QS_METRIC_HUBER_VOX     1.5
#define QS_METRIC_SOURCE_MAX_VOX 2.0 /* total uncertainty envelope, not per step */
#define QS_METRIC_MOVE_TOL_VOX  0.002
#define QS_INFILL_CT_TARGET     120.0
#define QS_INFILL_CT_MIN        70.0
#define QS_INFILL_DARK_COST     256.0
#define QS_INFILL_LENGTH_RATIO  2.5
#define QS_INFILL_MARGIN_MIN    8.0
#define QS_INFILL_DARK_FRACTION 0.10
#define QS_INFILL_DARK_RUN      4.0
#define QS_INFILL_GUIDE_REACH   6.0 /* one axial step of continuation, below a wrap pitch */
#define QS_INFILL_GUIDE_WEIGHT  0.25
#define QS_INFILL_PHASE_MARGIN  0.25 /* radians of local fold backtracking; winding stays fixed */
#define QS_INFILL_PARAMETER_MIN 0.10 /* positive arc separation, relative to average */
#define QS_INFILL_PARAMETER_PRIOR 0.01
#define QS_INFILL_PARAMETER_NEIGHBOR 0 /* ordered row stitching supplies correspondence instead */
#define QS_INFILL_TANGENT_REACH 4
#define QS_INFILL_CONTINUE_STEP 0.5
#define QS_INFILL_CONTINUE_PRIOR 1.0
#define QS_INFILL_PROJECT_WINDOW 16
#define QS_INFILL_CONTINUE_ENABLE 0 /* fixed phase columns cannot carry normal-flow material coordinates */
#define QS_INFILL_STITCH_BAND 128
#define QS_INFILL_STITCH_FAN_COST 4.0
#define QS_INFILL_STITCH_MISS_COST 10000.0
#define QS_FLATTEN_ITERATIONS   40
#define QS_FLATTEN_PROXIMAL     1e-8
#define QS_FLATTEN_CONTROL_STEP 16.0 /* voxel pitch of bilinear UV displacement controls */
#define QS_FLATTEN_FINE_DAMPING 0.5 /* disjoint TAUCS vertex-block correction after the coarse solve */
#define QS_FLATTEN_ROW_PRIOR 1e-8 /* translation gauge for material-coordinate initialization */
#define QS_FLATTEN_ROW_MIN 0.01 /* strictly positive row separation relative to column addresses */
/* Optional attached source-UV repair; no production caller until qualified. */
#define QS_ATTACH_METRIC_MIN 0.75
#define QS_ATTACH_METRIC_MAX 1.25
#define QS_ATTACH_PENALTY 16.0
#define QS_ATTACH_REWEIGHT_STEPS 32
#define QS_ATTACH_PRESSURE_GAIN 4.0
#define QS_ATTACH_PRESSURE_MAX 1e6
#define QS_ATTACH_LINEAR_RESIDUAL 1e-9
#define QS_ATTACH_LOG_SECONDS 1.0
/* Region search interleaves local solving and obstruction-driven context
 * growth. These are scheduling quanta, never geometric acceptance limits. */
#define QS_REGION_SOLVE_SECONDS 2.0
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
/* B2G (adopted 2026-10-05 by the user after the dragon smoke-band assembler A/B:
 * coverage 0.9824 -> 0.9868, kept area +0.69%, torn seams 25 -> 22, faces -20%,
 * split -27%; mesh level 162 retained charts accepted, 18 accepted charts
 * retained): three topology retries (was 1), the mid-Lloyd probe abort at
 * k = 3 with the winding (> 20 faces) and topology rules, and the manifold
 * guard.  OUTPUT-CHANGING relative to cube_mesh_20261005d; engine
 * cube_mesh_20261005e.  Set 1 / 0 / -1 / 0 / 0 for the pre-B2G meshes. */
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
/* sheet_layers --coverage-columns (2026-10-25, the user: no whole-ribbon overview texture; the block planner reads the
 * covered columns straight from the mesh): a vertex marks its column and this many columns each side, so a block is cut
 * only in a real gap (the ribbon's pieces lie ASM_READING_RIBBON_GAP = 32 apart; a face's edge is ~1-2 px) */
#define SHEET_COVERAGE_COLUMN_DILATE 4
/* raw_sample's resident RAW store (2026-10-25): the chunks one process reads from a raw zarr stay in memory for every
 * later cube table over the same zarr, up to this many GB; past it, chunks load into the table's arena as before.  The
 * PHerc0358 32^3 block export built 569 cube tables over one 69 GB raw zarr and each re-read and re-copied all of it
 * (20-27 s and 78 GB of arena per window). */
#define SHEET_LAYERS_RAW_RESIDENT_GB 96
#define SHEET_LAYERS_STEP_VOX 1.0
#define SHEET_LAYERS_OFFSET_VOX 0.0
/* --v8in: the 24-layer contract of the ink-8um v8-in models (YoussefMoNader/ink-8um-v8in and its
 * PHerc1447 fine-tune): offsets -11.5..+11.5 vox at SHEET_LAYERS_STEP_VOX, layer index inward as
 * ever (2026-09-29; the default 21-layer volume is reader-v2's). */
#define SHEET_LAYERS_V8IN_DEPTH 24
#define SHEET_LAYERS_NORMAL_SMOOTH 2      /* one-ring passes over oriented normals */
#define SHEET_LAYERS_TILE_COLS 1024       /* work tile: ~70 MB per thread at H = 3,000 */
#define SHEET_LAYERS_GEOMETRY_TILE_ROWS 1024 /* geometry scratch is bounded in both dimensions */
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
/* 1: every chart flattening factors its symmetric solves once (TAUCS supernodal
 * Cholesky, af_solver_*) and back-substitutes per ARAP / LSCM / Tutte solve,
 * keeping a solution only when it meets the PCG tolerance; 0: the historical
 * Jacobi PCG everywhere except the crumpled rescue.  1 since 2026-10-05 (the
 * clean stage was 84% Jacobi PCG; see asm_flatten.c af_direct). */
#define ASM_FLATTEN_DIRECT 1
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
 * the bottom-up's split leaves spent 998 of 1,800 s here (196 charts ran to
 * the 60 s cap with nothing certified). A recovery starting from more than
 * MAX_BAD strict failures is not attempted; the rest stop after MAX_STEPS
 * (keeps 97% of the measured successes, saves ~62% of the steps). */
#define ASM_FLATTEN_BAND_RECOVER_MAX_BAD 256
#define ASM_FLATTEN_BAND_RECOVER_MAX_STEPS 400
/* PCG tolerance of the SLIM metric continuation's inner solves (residual relative
 * to the initial correction; SLIM's own default 1e-5).  Measured 2026-10-05 on 12
 * dragon cubes: PCG is 85% of the continuation's time at ~44 PCG iterations per
 * outer iteration (output/asm_mso_20261005/NOTES.md).  Output-changing lever. */
#define ASM_FLATTEN_SLIM_PCG_TOLERANCE 1.0e-5
/* stdio buffer of the chart store's (.asc / .asr) streams; the CRT default is 4 KB.
 * Changes only how many WriteFile/ReadFile calls a checkpoint takes, never its bytes. */
#define ASM_STORE_IO_BUFFER ((size_t)16 << 20)
/* Seam correspondences across the cube gap: trim inset 1 vox per side plus
 * BPA erosion ~1.2 gives ~4.4-vox gaps; 3.5 vox is the in-tree pair gate
 * (group_graph.h) and stays under half the 7-vox inter-wrap clearance. */
#define ASM_SEAM_MAX_VOX 3.5
/* relate.seam_adaptive (opt-in, 2026-10-12): candidates up to CAP_VOX, then each seam keeps its pairs within
 * max(ASM_SEAM_MAX_VOX, median + MAD x 1.4826 x MAD-deviation of its own gaps). Measured on PHerc0139 4x5x5
 * with fixed gates 3.5 / 5 / 6: area in >= 40k pieces 54 / 84 / 90%, tears 0 / 1 / 3; 1218's fine pile keeps
 * 95% of its pairs under 3.5. CAP_VOX stays under half the scrolls' layer distance (11-14 vox). */
#define ASM_SEAM_ADAPTIVE_CAP_VOX 6.0
#define ASM_SEAM_ADAPTIVE_MAD 3.0
/* Continuation runs follow original mesh boundary arcs on both sides. These
 * are the existing run budgets, measured in source length instead of UV/PCA
 * extent. Short observations remain obligations once a full run is present. */
#define ASM_CONT_RUN_MIN_SAMPLES 6u
#define ASM_CONT_RUN_MIN_LENGTH 8.0
#define ASM_CONT_RUN_MAX_STEP 16.0
#define ASM_CONT_RUN_MAX_LENGTH_ERROR 4.0
/* The same budgets in boundary edges (AsmBoundary_order_scaled; assembler quality
 * review 2026-10-05). The absolute limits are regime-bound: on coarse chart stores
 * two charts' boundaries differ by about one boundary edge between consecutive
 * witnesses. Measured on PHerc1203 umbcand1:
 *   - boundary edges: p50 4.5, p99 6.45 vox;
 *   - accepted joint links: |arc_a - arc_b| p99 4.0 vox;
 *   - run-less consecutive pairs: p95 5.5 vox.
 * The 4 / 16 vox limits drop 427 of the 430 run-less relations with >= 6
 * witnesses (cand-1 seam 6903: a 98.6 px slit inside one piece). Scaled by the
 * charts' mean boundary edge e: the tolerance is max(4, 1.4 e) and the step
 * max(16, 3.5 e). Both are the old limits while e <= 2.86 vox (tolerance) /
 * 4.57 vox (step). */
#define ASM_CONT_RUN_ERROR_EDGES 1.4
#define ASM_CONT_RUN_STEP_EDGES 3.5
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
/* Relate's contacts inside one cube (2026-10-21, ar_seam_self).  The mesher splits sheets inside a cube (OverlapSep at
 * folds and overlaps, BridgeCut at bridges, then re-BPA of each piece) and relate only ever matched the boundaries of
 * two NEIGHBOURING cubes, so those splits were permanent: the PHerc0358 centred 4x5x5 held 247 touching chart pairs
 * inside one cube with no relation (80,695 boundary contacts; the off-axis box 95), and pieces stayed short.  INCUBE 1
 * matches the boundaries of different charts of one cube as ar_seam_pair matches two cubes' (mutual nearest across
 * charts, the same distance gate and normal test); the relations then take the same grouping, rigid fit and gates,
 * and the assembly's stacked-layer cannot-links and certificate still keep two touching sheets apart.  FACE_MARGIN
 * (vox) keeps boundary points this close to a cube face out: the cube-pair seams own the faces. */
#define ASM_RELATE_INCUBE 1
#define ASM_RELATE_INCUBE_FACE_MARGIN 1.5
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
/* Nominate by witness paths, then the LAYER SKIP (ray hits of layer pairs that
 * stack one side of the join on the other side or on one of its join
 * neighbours: the signature of a step between touching wraps), then the
 * centroid radius step; a single-witness path with no skip is deferred to the
 * assembler's stacked-layer certificate rather than cut. The centroid step
 * alone picks steep continuations: PHerc1203 z-tall piece 695 (user-marked
 * 2026-10-06), one witness cut its contact and then eight true seams in turn;
 * on that inventory 55% of single-witness zero-skip cuts sent their witness on
 * to another path (A/B classes: skip pick 23%, unique bottleneck 17%, tied
 * bottleneck 26%). Rule by vesuvius-c-02. 0 = the centroid step.
 * ON since 2026-11-04 (the user, after the PHerc0358 c10bk2dc5 defect d20261104T170159821492Z: "Get the seam test going
 * and test it"): on that box the centroid step had dropped four geometrically clean cube-face seams (rms 0.46-1.9 vox,
 * normal gap <= 0.03) of one piece on single witnesses with radial steps of 94-129 vox, leaving a mesh-shaped strip in
 * other regions; the replay (--layer-cut-trace-case) on its inventory: centroid step 292 drops in 13 passes, local skip
 * 193 drops in 5 passes + 41 witnesses deferred to the assembler's certificate, every kept join single-witness (98 of
 * 99) with seam rms median 0.8 vox, nothing new dropped. VES_ASSEMBLY_LAYER_CUT_LOCAL_SKIP=0|1 overrides (=0 is the
 * control of the A/B; sa_layer_cut). vesuvius-c-61's first-pass A/B on that box (output/layer_cut_local_skip_20261104):
 * all four strip seams kept, piece 778 410,878 -> 505,473 vox^2, overlaps 0, merger test unchanged. In the engines of
 * record from 2026-11-04 (the user: "adopt the rule from vesuvius-c-61 for seam testing into the engines of record"). */
#define ASM_LAYER_CUT_LOCAL_SKIP 1
/* asm_level (2026-10-06, user: "the assembly here needs to be straighter and
 * tighter for us to have any chance of reading it"): a reading layout for a
 * piece -- per-chart turns that point the scroll axis up the page, smoothed
 * over closed seams, translations re-solved over the seam correspondences
 * (TAUCS). A correspondence: boundary vertices of two charts within SEAM_VOX
 * in 3-D and CLOSED_PX in the layout (open slits stay open). SMOOTH weighs the
 * turn smoothing across a seam of SEAM_SAT or more correspondences against
 * one median chart's own axial-gradient fit (~sqrt(SMOOTH) charts of
 * smoothing); every SAMPLE-th vertex enters the fits. */
#define ASM_LEVEL_SEAM_VOX 1.5
#define ASM_LEVEL_CLOSED_PX 4.0
#define ASM_LEVEL_SMOOTH 200.0
#define ASM_LEVEL_SEAM_SAT 20.0
#define ASM_LEVEL_SAMPLE 4
/* Robust passes over the turn field: a chart's own fit keeps a Cauchy weight
 * 1 / (1 + (r / ROBUST_DEG)^2) of its residual against the field. On region
 * 700 the first cut (SMOOTH 20, no robust pass) turned charts up to 124 deg
 * and opened seams 1.45 -> 3.18 px rms for an arch 585 -> 109 px. */
#define ASM_LEVEL_ROBUST_DEG 10.0
#define ASM_LEVEL_ROBUST_ITERS 2
/* SUBREGIONS (sheet_assemble --subregion-case, asm_repair_subregion.inc; user
 * 2026-10-06: "tests each subregion if it can and should be tightened or
 * straightened ... big sprawly messes, or things with both sides of the same
 * edge in them but dislocated, or other obvious candidates: yes; individual
 * sheets or kibble, no"). A piece is a frame of the finished run. Kibble is
 * under the minimum piece (the case's argument); an individual sheet has
 * fewer than MIN_CHARTS charts; a BIG piece has BIG_AREA (a million vox^2,
 * about 0.88 cm^2 at 9.36 um). A SPRAWL (straighten) is a big piece with at
 * least MIN_FITTED charts with an axial fit and either a spread of their axial
 * directions of SPREAD_DEG or a bend of its axial lines of ARCH_PX and
 * ARCH_SHARE of its extent (z-tall region 700: arch 585 px over 40,724 px, left
 * end 30 deg). TIGHTEN: relations inside the piece whose correspondences lie
 * apart in the layout (beyond ASM_SEAM_TOLERANCE_VOX after their measured
 * gaps, at least MIN_CORR of them per relation) carrying DISLOCATED_CORR
 * correspondences in all, at any size; or, for a big piece, cross-wrap vetoes to
 * neighbours holding SOFT_SHARE of its area and at least the minimum piece.
 * (Neighbour triggers at every size, and unplaced charts as a trigger, flagged
 * 742 of the z-tall run's 980 pieces: nearly every small piece there borders a
 * veto. Unplaced charts beside a candidate still join its group.) A tightened group is kept only when
 * it loses at most AREA_LOSS of its area in pieces of the minimum, its largest
 * piece does not shrink, and it has fewer pieces or fewer dislocated
 * correspondences. TIGHTEN_DUPLICATES: the approved arm (v4 + cross-wrap
 * soft seams, subbox_ztall_c700) ejects duplicated surfaces too. The
 * straightening pass reserves STRAIGHTEN_SEC_PER_MFACE per Mface of candidate
 * pieces from the case's budget. */
#define ASM_SUBREGION_MIN_CHARTS 8
#define ASM_SUBREGION_MIN_CORR 6
#define ASM_SUBREGION_MIN_FITTED 8
#define ASM_SUBREGION_BIG_AREA 1.0e6
#define ASM_SUBREGION_SPREAD_DEG 12.0
#define ASM_SUBREGION_ARCH_PX 50.0
#define ASM_SUBREGION_ARCH_SHARE 0.01
#define ASM_SUBREGION_DISLOCATED_CORR 24.0
#define ASM_SUBREGION_SOFT_SHARE 0.05
#define ASM_SUBREGION_AREA_LOSS 0.005
#define ASM_SUBREGION_TIGHTEN_DUPLICATES 1
#define ASM_SUBREGION_STRAIGHTEN_SEC_PER_MFACE 30.0
/* Contradiction raster cell (vox) and the continuous contradiction weight
 * smoothstep bounds as fractions of the LOCAL layer distance. */
#define ASM_CELL_VOX 8.0
#define ASM_CONTRA_LO 0.25
#define ASM_CONTRA_HI 0.60
/* REGION RE-SEEDING (opt-in, fresh repair): when a required-source region's frontier is
 * exhausted, its largest unplaced remainder (grouped by required-source joins among unplaced
 * charts only) of at least MIN_AREA gets another seed, beyond the placed material, and grows;
 * up to MAX_PIECES pieces per region.  Measured 2026-09-22 on the layer-cut 21x21x21: 25.7% of
 * the eligible area was never attempted, cut off behind refused frontier charts; region
 * 1180's 9,032 unreached charts join its placed band only through 59 joins to refused
 * charts, and the 91 relations across its growth boundary were layer-cut drops (27),
 * cross-wrap rejections (25), weak, short or switched.  This lifts ans_seed_mode's rule that
 * a represented required frame is one sheet, so a region can publish several pieces.
 * 0 = off (one seed per region). */
#define ASM_REGION_RESEED 0
#define ASM_REGION_RESEED_MIN_AREA 20000.0
#define ASM_REGION_RESEED_MAX_PIECES 64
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
/* (2026-11-04, the user: "make sure that the cleaner drops the *correct* seam".)  A kept batch is not a minimal set:
 * each of its drops that did NOT part its charts is tried back alone, least implicated first (witness mass x
 * (2 - robust weight) ascending), and stays restored when the audited score does not fall by more than
 * RESTORE_SLACK_CELLS raster cells (the raster's own noise).  Measured on the PHerc0358 10^3 tenc box with the layer
 * cut's seam test on: round 1 dropped 24 relations in one batch, 12 bridges between two wraps the rigid pose had put
 * onto each other (a split chart's gate-passing seam had merged their components) and 12 that parted nothing, among
 * the latter the gate-passing seam 1288-1562 (rms 0.87, gap 0.02) whose loss left chart 1288 2 px inside its unrelated
 * neighbour 969 (445 overlapping triangle pairs, 257 vox^2).  RESTORE_MAX_TRIES bounds the pose solves per kept
 * round.  0 = keep whole batches (the old rule); VES_ASSEMBLY_CLEAN_RESTORE=0|1 overrides for an A/B. */
#define ASM_CLEAN_RESTORE 1
#define ASM_CLEAN_RESTORE_SLACK_CELLS 2.0
#define ASM_CLEAN_RESTORE_MAX_TRIES 64
/* (2026-11-05, vesuvius-c-61; the user: "yes 61" to the faster cleaning pass)  LOCAL TRIES: every clean2 try (a batch of
 * drops, one restoration, one extras removal) re-poses and re-audits only the pose-graph components its change touches;
 * every other chart keeps its pose, placed flag, mirror bit and component, every other relation its switch, robust
 * weight and witness mass, bit for bit; the running report moves by the touched part's difference, and one whole audit
 * at the end writes the final report.  Both the solve and the audit are separable by component (a component's chordal,
 * translation and Gauss-Newton systems are its own diagonal blocks; the raster keys cells by component; witness paths
 * run inside a component), so the decisions are those of the whole re-solve in exact arithmetic, not bit for bit (the
 * orderings, supernodes and the Gauss-Newton stopping test over the whole layout differ).  Measured need: 0358 run 2's
 * contact-split clean2 took 3,118 s = 37 restoration tries + 8 batch tries + 32 extras passes, each a whole solve and
 * audit of 891,404 charts (~40 s), while its largest component holds 1,868 charts.  Measured A/B (same build, off vs on;
 * output/qp_speed_20261105 section 8): identical clean2 decisions, scores and pair counts on the C4, tenc and PHerc1203-crop
 * inventories (nine clean2 stages), identical first-pass pieces and tears on C4 and tenc, deliverables byte-identical except
 * the untouched components' pose bits in the .asr checkpoints; clean2 wall 3.1 -> 0.1 s (C4), 76.9 -> 2.5 s and
 * 71.1 -> 2.2 s (tenc), 712.7 -> 71.4 s (the crop).  The record's default since the user's adoption (2026-11-05 ~15:20 EST:
 * "yes adopt the faster cleaning pass"); 0 = whole re-solves, the previous record; VES_ASM_CLEAN_LOCAL=0|1 overrides (=0 is
 * the control). */
#define ASM_CLEAN_LOCAL_TRIES 1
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
/* (2026-11-05, vesuvius-c-61; the user: "Seems like the distortion is the winner here as well. I think promote.")  The
 * active set factors H exactly after a symmetric equilibration, H' = D H D with D = diag(H)^-1/2 (g and the rows scaled
 * by D, the answer unscaled), instead of ridging every coordinate under 1e-12 x max(diag) by 1e-8 x max(diag): the
 * restoration's barrier terms put diag(H) between 1e-8 and 1e15, so that rule had ridged nearly every coordinate and the
 * solver returned another QP's answer.  Measured (output/qp_speed_20261105): on the PHerc1203 crop's 88,770-coordinate
 * levels the ridged answers were not descent directions (model objective +1.1e8, +1.0e7, +3.2e10 against the optimum
 * -1.8e7, re-evaluated in numpy); equilibrated, the active set reaches the same optimum as an interior point to 1e-7 and
 * those levels take seconds (qp_7: 6,084 steps / 347 s -> 124 steps / 3.7 s), while unridged levels are unchanged
 * (qp_8-10: the same objectives, steps within 2).  The crop A/B, the record 33559 vs equilibration 33558: wall 18,527 ->
 * 16,296 s, pieces 10,950 -> 10,966, tears 6,890 -> 6,914, largest piece 127.3M -> 128.1M, refusals 15,217 -> 15,227
 * with the same reasons, restoration QPs refused 1 -> 0 and ridged 8,687 -> 2,415 (what remains has no curvature at
 * all); C4 the same counts.  0 = the ridge rule as before; VES_ASQP_EQUILIBRATE=0/1 overrides (the control). */
#define ASM_ASQP_EQUILIBRATE 1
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
/* Diagnostic native sequence: reserve final write/audit/preview time from
 * the requested total allowance; measured 10x10x10 finalization is ~110 s. */
#define ASM_REPAIR_SEQUENCE_FINALIZE_SEC 170.0
/* Compact work is bounded by elapsed time and local workspace bytes. These
 * counts now protect signed indices only, not the density of original mesh. */
#define ASM_REPAIR_PATCH_FACES 2147483647u
#define ASM_REPAIR_PATCH_FIELD_FACES 2147483647u
#define ASM_REPAIR_PATCH_COORDINATES 2147483647u
/* Per-transaction storage, excluding the reusable immutable whole sheet.
 * Includes conservative field/assembly preflight and sampled process growth. */
#define ASM_REPAIR_PATCH_BYTES ((size_t)2*1024*1024*1024)
/* Reserve bounded assembly time for joining represented pieces before the
 * final audit. Short fixtures reserve a quarter of their available work. */
#define ASM_REPAIR_COMPONENT_JOIN_SEC 120.0
#define ASM_REPAIR_COMPONENT_JOIN_WORK_FRACTION 0.25
#define ASM_REPAIR_COMPONENT_PATCH_SEC 10.0
#define ASM_REPAIR_COMPONENT_PATCH_FACES ASM_REPAIR_PATCH_FACES
#define ASM_REPAIR_COMPONENT_FIELD_FACES ASM_REPAIR_PATCH_FIELD_FACES
/* A complete represented piece may be densely tessellated. Budget its local
 * field and contact workspace, including a possible elastic refinement;
 * the reusable whole-sheet field is outside this transaction allowance. */
#define ASM_REPAIR_COMPONENT_PATCH_BYTES ((size_t)8*1024*1024*1024)
/* Experimental bottom-up merges. One attempt per pair of node ids; its
 * joint correction may use MIN_SEC plus SEC_PER_MFACE per million faces of
 * its first band's local field (a work allowance, not a material cutoff),
 * all of it in the first level if needed; a wider level runs only after
 * progress, in what remains. Exhausting it ends the attempt with its best
 * measured state. 2026-09-26: at 30 s/Mface,
 * with the first level given half, refused 1447 10^3 corrections spent their
 * time in setup (~10 s/Mface) and fitting (~16 s/Mface) and reached the
 * contact clearance with 0.03 s left; corrections now run concurrently. */
#define ASM_REPAIR_HIERARCHY_BYTES ASM_REPAIR_COMPONENT_PATCH_BYTES
#define ASM_REPAIR_HIERARCHY_MIN_SEC 4.0
#define ASM_REPAIR_HIERARCHY_SEC_PER_MFACE 60.0
/* After the fast join correction, permit one complete-component restoration
 * within the shared campaign deadline and workspace allowance. The 0483A
 * missing-square control needs about 80-90 s with unchanged geometry gates;
 * the narrow correction's allowance and disabled closure could not reach it. */
#define ASM_REPAIR_HIERARCHY_RESTORE_SECONDS 120.0
/* Plans of one anchor lineage computed together in a commit wave. Each is
 * computed against the lineage as the wave began; one after the first is
 * published only while nothing it measured has changed, and otherwise waits
 * for the next wave. A constant, so results do not depend on the thread
 * count. 2026-09-26: 0139 10^3 top rounds spent 19 waves on 3 anchors. */
#define ASM_REPAIR_HIERARCHY_WAVE_CORES 8
/* (2026-11-05, vesuvius-c-4c; the user via vesuvius-c-28: "pay the damned nanosecond") A round's lineages advance as a
 * dataflow instead of in lock-step waves (AhbDataflow): each lineage forms, computes and publishes its waves exactly as the
 * wave schedule does, but a lineage whose jobs are done publishes and starts its next wave while another lineage's
 * straggler still runs. At the round's end every order-dependent label (node ids, attempt and stamp numbers, refusal
 * records, the commit-time ledger rows) is renumbered into the wave schedule's (wave, plan index) order, so the outputs are
 * the wave schedule's bytes. Premise: a correction and a publication read nothing another lineage's publication changes
 * (VES_ASSEMBLY_WAVE_AUDIT=N recomputes every Nth job after other lineages' publications and compares it bit for bit: C4
 * 195/195). Measured: C4 identical at 4/8/16/24 workers on a loaded box; the waits it removes were 18-41% busy rounds
 * (PHerc1203 crop at 20 threads: 3.6 busy; 0358 32^3 run 1: 13.0 of 32). VES_ASSEMBLY_DATAFLOW=0 is the control. */
#define ASM_REPAIR_HIERARCHY_DATAFLOW 1
/* Single interface chart-pair fits a survey tries, heaviest seams first,
 * when the least-squares fit over the whole interface leaves conflicts: one
 * seam that disagrees with the others fails every seam of a joint fit, while
 * the component finisher's single-relation rigid joins succeeded on 628 such
 * PHerc1447 10^3 pairs (2026-09-26). */
#define ASM_REPAIR_HIERARCHY_SURVEY_FITS 4
/* Least gap between bottom-up root frames in the finisher's join field; the
 * widest joining root's extent raises it (see ahb_separate). */
#define ASM_REPAIR_HIERARCHY_FRAME_GAP_MIN 1024.0
/* Budget levels a converged bottom-up reduction may add for corrections that
 * ran out of their allowance: each level multiplies it by 4.  One level since
 * 2026-10-05: the 16x level cost 740-910 of 1,586-2,059 s for 0-2 tiny merges
 * on PHerc1203 8x5x6 and 17,625 s for 28 small joins (smaller sides <= 0.47 M
 * vox^2) on the dragon 21x10x12, while the 4x level kept the escalation's
 * real joins (74 on the dragon 21x10x12). */
#define ASM_REPAIR_HIERARCHY_BUDGET_LEVELS 1
/* Reduced-space constraint projections with at most this many unknowns use
 * the dense dual active-set QP (DenseQp_solve: O(n^2) per active-set change,
 * O(planes) per sweep); wider ones use OSQP. On PHerc1203 cand1 the
 * deformation steps had 12 unknowns at p50, 28 at p90 and 48 at most. */
#define ASM_REPAIR_DENSE_QP_MAX_N 256
/* Seconds for the metric-band recovery of one leaf whose own flattening
 * fails the chart metric (api_recover, as the aligned admission runs it). */
#define ASM_REPAIR_HIERARCHY_LEAF_RECOVER_SEC 5.0
/* Seconds to open and re-flatten one leaf whose source has a proved
 * orientation obstruction (api_cut_recover on its private run; PHerc0139
 * 4x5x5 chart 624, 17,512 faces, took 0.8 s). */
#define ASM_REPAIR_HIERARCHY_CUT_SEC 10.0
/* Tear policy (user-approved, 2026-09-27). TEARS: the finisher keeps every
 * piece that reaches the minimum area and records the required seams
 * between two kept pieces as tears (ASM_REL_TORN) instead of keeping only
 * the largest piece of each source region. TEAR_CUTS: a cone cut whose
 * seams cannot close within the seam tolerance is re-flattened with its cut
 * seams torn. ADMIT_EXTRAS: charts the legacy global pose solve routed to
 * extras for contradicting it (EXTRAS alone) enter as ordinary leaves;
 * under A/B against 0. */
#define ASM_REPAIR_HIERARCHY_TEARS 1
/* Seam re-closure before selection (asm_reclose.c, 2026-10-12): a root with a
 * failing required seam between two of its own charts is re-closed by one
 * rigid motion per chart, and the motion is kept only when the root's own
 * selection is no worse in tears, kept area and the sum of piece area^2, one
 * of them strictly better, with no more material contacts. MEASURED WITHOUT
 * TARGETS: on the PHerc1218 rungs no root has a failing internal required seam
 * (job 5866: 0 roots); every tear lies between two final roots, ~80% at an
 * ejected chart (analysis/tear_owners.py), so it stays off (VES_ASSEMBLY_
 * RECLOSE=1 turns it on); SEC bounds the pass, largest roots first; roots of
 * SERIAL_FACES faces and more run one at a time with every worker inside. */
#define ASM_REPAIR_HIERARCHY_RECLOSE 0
#define ASM_REPAIR_HIERARCHY_RECLOSE_SEC 1800.0
#define ASM_REPAIR_HIERARCHY_RECLOSE_SERIAL_FACES 1000000
/* Source re-certification (assembler quality review 2026-10-05): a bottom-up
 * case on an inventory re-tests the relate joins left without a source run
 * with the edge-scaled boundary order (AsmBoundary_recertify_sources,
 * ASM_CONT_RUN_*_EDGES), so they become required joins rather than slits
 * inside pieces (PHerc1203 cand-1 seam 6903). Under A/B against 0. */
#define ASM_REPAIR_HIERARCHY_SOURCE_RECERT 1
/* Torn cone cuts (a cut leaf that cannot close opens as a recorded tear) are
 * off: on PHerc0343_c 10^3 (r58, 2026-09-28) a torn cut leaf certified clean
 * but self-overlapped in the final audit (84 triangle pairs, 46.9 vox^2 in
 * chart 514), leaving the box unqualified. On PHerc0139 10^3 they opened one
 * chart (12,236 vox^2). Under investigation. */
#define ASM_REPAIR_HIERARCHY_TEAR_CUTS 0
#define ASM_REPAIR_HIERARCHY_ADMIT_EXTRAS 1
/* Split leaves: a leaf that no recovery or cut certifies is split by the
 * crumpled rescue (AsmFlatten_rescue_crumpled) into certified pieces and an
 * excluded remainder, within SPLIT_SEC per chart; pieces under
 * SPLIT_MIN_PIECE_AREA vox^2 join the remainder. */
#define ASM_REPAIR_HIERARCHY_SPLIT_LEAVES 1
#define ASM_REPAIR_HIERARCHY_SPLIT_SEC 60.0
/* Cut and split leaves start no candidate after this share of the work before
 * the finalize reserve, and each candidate's allowance ends there too
 * (ahb_cut_leaves, ahb_split_leaves): on PHerc0826 10^3 (r62, 1,800 s) the
 * split phase took 2,318 s and no merge round ran. On PHerc0175B at 7,200 s
 * (merges converge early) any cap gives up coverage: uncapped 89.50%, 0.5
 * 88.78%, 0.25 82.79% (unqualified). 1.0 leaves the phase uncapped; dense
 * boxes get a longer budget instead (PHerc0343_c qualified at 3,600 s). */
#define ASM_REPAIR_HIERARCHY_LEAF_REPAIR_SHARE 1.0
#define ASM_REPAIR_HIERARCHY_SPLIT_MIN_PIECE_AREA 10.0
/* The tile cut (AsmFlatten_tile_cut, 2026-10-12): split leaves are cut along normal-cone tiles into their
 * largest certified pieces instead of excising crumpled rings (AsmFlatten_rescue_crumpled). Measured on 48
 * real PHerc1218 split candidates the rescue refused (G:/vesuvius/experiments/2026-10-12_asm_fix/runs/
 * probe_split): tiles certify 99.2% of the area; warm regrow keeps 69-71% of each chart in its largest piece
 * and 91-92% in pieces of >= 1,000 vox^2, at 10.7 s a chart, where the rescue certified 6% (60 s cap) and 59%.
 * Tiles of at most TILE_FACES faces, every normal within CONE_DEG of the tile seed's, halved on failure down
 * to MIN_FACES; LIGHT tiles skip the global SLIM continuation (-11% time, same area); a warm union runs
 * WARM_ITERS ARAP iterations (10 vs 30: same area, -7% time). SPLIT_TILES 0 restores the rescue
 * (VES_ASSEMBLY_SPLIT_TILES=0|1 overrides it for an A/B). */
#define ASM_TILE_CUT_TILE_FACES 4096
#define ASM_TILE_CUT_MIN_FACES 64
#define ASM_TILE_CUT_CONE_DEG 60.0
#define ASM_TILE_CUT_LIGHT 1
#define ASM_TILE_CUT_WARM_ITERS 10
/* a union first tries its averaged seed with only the local band recovery (no global solve); 0 until
 * measured (VES_TILE_LOCAL_FIRST=1 in the probe) */
#define ASM_TILE_CUT_LOCAL_FIRST 0
/* a tile first tries its certified source projection (AsmFlatten_chart_projected: O(n), no solve); 0 until
 * measured (VES_TILE_PROJECTED_FIRST=1 in the probe). Probe 2026-10-12 (48 refused 1218 charts, one binary):
 * -5% tile-cut time, same pieces -- small */
#define ASM_TILE_CUT_PROJECTED_FIRST 0
/* a warm union whose stitched seed already certifies (oriented, chart certificate, contact-free) is accepted
 * as it stands, without the ARAP and band recovery of af_flatten_warm (63% of the tile cut's time in the
 * routeall inventory); 0 until measured (VES_TILE_STITCH_FIRST=1 in the probe). Probe 2026-10-12 (48 refused
 * 1218 charts): tile cut -18% / -24%, 62-64% of unions accepted on the stitch, pieces mixed */
#define ASM_TILE_CUT_STITCH_FIRST 0
/* before any solve, a warm union first tries its averaged seed (the two certified maps rigidly aligned, shared
 * vertices averaged) as it stands: no factorization at all; 0 until measured (VES_TILE_AVERAGE_FIRST=1) */
#define ASM_TILE_CUT_AVERAGE_FIRST 0
/* Star unions in the regrow (opt-in, clean.tile_star): pairs taken in order of shared boundary form stars, an
 * unused pair anchored on its larger group, a pair meeting an anchor adding its other group as a member (members
 * never anchor), at most STAR_MAX members; a star is one warm union (members aligned onto the anchor), and a failed
 * star falls back to the anchor with its strongest member. The pairwise matching merges a group with ONE neighbour
 * per round and re-flattens it each time: the 1218 probe needed 13-57 rounds where log2(tiles) is 6-8. */
#define ASM_TILE_CUT_STAR 0
#define ASM_TILE_CUT_STAR_MAX 8
/* Local warm unions in the regrow (opt-in, clean.tile_local_arap): a union first holds its largest group beyond
 * LOCAL_RINGS rings of the vertices it shares with the rest and solves only the remainder from the averaged seed (ARAP with
 * the held vertices pinned), under the unchanged acceptance (band recovery, chart certificate, contact walk), falling
 * back to the global warm union when that does not certify. Measured 2026-10-13 on p1218_6 (6156): the warm unions
 * solved 640M faces in all, 50M of them outside each union's largest group; they are 99% of the regrow, 40% of flatten.
 * A LEVEL: 1 (v1) solves the ARAP locally but runs the band recovery, the certificate and the contact walk over the whole
 * union; 2 (v2) also runs the band recovery on the solved faces with the held vertices pinned and walks only the contact
 * pairs with a moved face (exact: the held faces keep the large group's certified map). 0 until the rung A/B. */
#define ASM_TILE_CUT_LOCAL_ARAP 0
#define ASM_TILE_CUT_LOCAL_RINGS 12
/* The flatten cascade's recovery seeds (clean.recovery_seeds): after seed 0 fails, AsmFlatten_chart and
 * AsmFlatten_chart_certified try seeds 3, 2, 1 under the chart certificate. On the 1218 tile-cut inventories they
 * certified 12 of 150,072 profiled 21^3 charts (seed 3: 9, seed 2: 3) and none of the 4,102 / 4,226 charts of
 * the two 6^3 rungs; a chart they would have certified is cut by the tile cut instead, and a tile they would have
 * certified is halved. Their cost is in the step profile (AF_PROF_RECOVERY). 1 until measured. */
#define ASM_FLATTEN_RECOVERY_SEEDS 1
/* inside the tile cut (its tiles and unions) the local band recovery stops after this many L-BFGS steps (0 = the
 * flattener's own ASM_FLATTEN_BAND_RECOVER_MAX_STEPS). Measured 2026-10-12 on p1218_6 (tcfast inventory): 95% of
 * band steps are in calls that run to the 400 cap and are refused; accepted calls take p50 5 / p90 24 steps; a cap
 * of 100 keeps 98% of the accepted ones (a failed tile is halved and re-certified). 0 until the rung A/B. */
#define ASM_TILE_CUT_BAND_STEPS 0
/* after the regrow, each kept tile-cut piece is relaxed once from its own certified map (af_flatten_warm under the
 * cut's band cap); the relaxed map replaces it only when it certifies. Opt-in: averaged and stitched unions leave
 * their seams unrelaxed, and p1218_6's tears rose 17 -> 30 -> 37 with the fast unions and the band cap (all between
 * charts of different cubes). 0 until the rung A/B. */
#define ASM_TILE_CUT_POLISH 0
/* band-first (opt-in): right after ARAP, a map with at most ASM_FLATTEN_BAND_RECOVER_MAX_BAD strict-band failures
 * first tries the local band recovery (at most ASM_FLATTEN_BAND_FIRST_STEPS L-BFGS steps); certified, it skips the
 * metric continuation and the other recovery steps (they return at once on a map inside the band). Measured
 * 2026-10-12 (tcfast, p1218_6): the metric continuation spends 313 of its 593 single-attempt CPU-s on 188 charts
 * that ARAP left with at most 0.1% of their area outside the strict band. 0 until the rung A/B. */
#define ASM_FLATTEN_BAND_FIRST 0
#define ASM_FLATTEN_BAND_FIRST_STEPS 100
/* The local band recovery's stall stop (asm_flatten.c af_band_stalled; config clean.band_stall): a recovery whose
 * band loss fell by less than STALL_REL over the last STALL_STEPS steps stops, refused. A refused recovery leaves its
 * map unchanged, so the stop is exact whenever it only ends recoveries that would have been refused anyway. Measured
 * on the PHerc1218 21^3 inventory (5818): all 46,729 refused recoveries ran the full step limit (400), 90% of every
 * band step, against 5 (median) / 116 (p99) steps for the 144,495 accepted. Off until its rung A/B. */
#define ASM_FLATTEN_BAND_STALL_STEPS 0
#define ASM_FLATTEN_BAND_STALL_REL 1e-3
/* the band recovery's certificate restricted to what a step can change (asm_flatten.c, AfBandFast; 2026-10-13): 0 = the
 * full certificate at every step, 1 = restricted (exact), 2 = verify (both; the full one decides; mismatches counted).
 * VES_ASSEMBLY_BAND_FAST overrides. ON since its rung A/B (2026-10-13, p1218_3: inventory byte-identical, flatten -15%,
 * band -61%; verify: 51,047 certificate decisions, 0 mismatches). */
#define ASM_FLATTEN_BAND_FAST 1
/* the excise cut's ring of faces around a map's strict-band failures (vertex rings) */
#define ASM_EXCISE_RINGS 4
/* clean.tile_cut routes a chart whose ARAP map leaves more than this area fraction outside the strict band
 * straight to the tile cut (no recovery steps). Measured on the PHerc1218 rung (p1218_6 profile): above 10%,
 * 92-97% of charts ended uncertified after the whole cascade, which spent 1,366 s on 324 of them. */
#define ASM_CLEAN_ROUTE_BAD 0.10
/* Certified recovery of a valid map (2026-10-21).  The inventory's first flatten (seed 0, then SLIM) can return a VALID
 * map far outside the chart certificate: SLIM's line search runs out on a strongly curved chart and the map is kept as
 * it stands, SUSPECT (PHerc0358 centred 4x5x5: 329 charts; chart 1497, 70,888 faces, stopped at iteration 7 with sigma
 * 0.001..23).  The recovery seeds ran only when seed 0 failed outright, so they never saw these charts.  Relate then
 * judges seams on such maps: 69% of its isometry rejections on that box were one surface (distances between seam points
 * along the two meshes agreed to a median 1.1%; the maps disagreed by 41%).  With 1, a valid map without the chart
 * certificate is flattened again from the recovery seeds (conformal, mean-value, capped conformal, each refined by
 * SLIM); the first certified map replaces it, otherwise the valid map stays (SUSPECT). */
#define ASM_CLEAN_CERTIFIED_RECOVERY 1
/* The clean stage's leaf certification (AsmCleanOpts defaults; clean.tile_cut / clean.excise_cut override): a chart
 * whose map fails the chart certificate is cut in the inventory into certified pieces by the tile cut (normal-cone
 * tiles, warm-stitched regrow), with the charts above ASM_CLEAN_ROUTE_BAD routed to it straight from ARAP, and the excise
 * cut off. Measured as the 1218 21^3 re-run (inventory 5818 -> bottom-up 5992, 2026-10-12) against production: wall
 * 12.7 -> 7.1 h, kept area after the 40k rule 577M -> 678M vox^2 (+17.5%), area-weighted piece +37%, N90 8,021 -> 5,039,
 * but torn seams between kept pieces 205 -> 558. Before 2026-10-13 the defaults were off / on (the bottom-up's leaf
 * stage certified instead). */
#define ASM_CLEAN_TILE_CUT 1
#define ASM_CLEAN_EXCISE_CUT 0
#define ASM_REPAIR_HIERARCHY_SPLIT_TILES 1
/* A tile cut divides a chart's relations among its pieces by witness. A divided-off group below relate's own
 * floor for a short seam (AR_SHORT_MIN_LEN 12 vox, AR_SHORT_MIN_CORR 6) is not a source obligation of its
 * piece: it keeps its witnesses as an optional seam. On the 1218 rung 9 of the tile cut's 24 tears were such
 * fragments (3.7-45 vox). The rescue's splits are unchanged. */
#define ASM_SPLIT_FRAGMENT_MIN_LEN 12.0
#define ASM_SPLIT_FRAGMENT_MIN_CORR 6
/* 1: the join phase also tries source seams the legacy cleaning loop dropped
 * (ASM_REL_DROPPED) for contradicting the global pose solve; 0 keeps them
 * out (A/B, 2026-09-27: 26,282 vox of failing dropped seam arc between placed
 * charts on PHerc0139 10^3, a quarter of the join-related border). Measured
 * r51 vs r52: 996 -> 1,017 pieces, border 1.044M -> 1.048M vox, joins 772 ->
 * 754: the join phase spent its time on stacked dropped joins. Off. */
#define ASM_REPAIR_HIERARCHY_JOIN_DROPPED 0
/* A legacy-dropped source seam joins in the join phase when it is the only
 * link between its two roots (ahb_join_mark). */
#define ASM_REPAIR_HIERARCHY_JOIN_DROPPED_SOLE 1
/* Stacked-layer merge certificate (assembler quality review 2026-10-06, with vesuvius-c-02; asm_layer_winding): a
 * merge whose union joins a relate layer pair (two charts one wrap apart along the normal) while the surface normal
 * turns by less than ASM_WINDING_FUSED_RAD between them stacks two wraps in one piece and is refused
 * (refused_stacked_layers); so is a merge that closes a loop turning by more than half a turn across its interface
 * (refused_winding_cycle). A pair closer than ASM_WINDING_WALL_PITCH x the larger of its charts' local pitches is a
 * duplicated surface: counted, never refused. Normals within acos(ASM_WINDING_AXIS_DOT) of the axis carry no
 * azimuth. Offline on the dragon band / dragon21 / PHerc0211 squares the turn is trimodal (0 / 2 pi / 4 pi) and
 * flat-confirmed for 98% of fused pairs away from the core. Under A/B against 0. */
#define ASM_REPAIR_HIERARCHY_STACKED_LAYERS 1
#define ASM_WINDING_FUSED_RAD 1.5707963267948966
#define ASM_WINDING_WALL_PITCH 0.6
#define ASM_WINDING_AXIS_DOT 0.95
/* v3 (2026-10-06): a fused wall pair is a CONFLICT EDGE of every ahb_judge of that union, so the correction's cover
 * ejects the cheaper of its two charts and the rest of the merge goes ahead; v2 refused the whole merge, which on
 * the dragon band's noise arm split the largest piece 6.23 -> 4.63 cm^2 to separate 3 fused pairs (280 of the 283
 * layer pairs it separated were honest turns across the cut). 0 = v2's refusal. */
#define ASM_WINDING_EJECT 1
#define ASM_WINDING_FUSED_CAP 256   /* fused pairs carried into one judgement */
/* v4 (2026-10-06): a DUPLICATED surface (two charts closer than the wall gate whose normals do not turn between
 * them: two copies of one layer) is a conflict edge too, so the cover ejects the cheaper copy and the piece keeps
 * one. With the layer-cut rejoin the PHerc1203 cand-1 sub-box carried 8-12 duplicated surfaces in pieces against
 * 3-5 without (a double-cover risk). Experiment; 0 = v3 (duplicates counted, never ejected). 1 since 2026-10-13: the
 * production v4rejoin build (bins/cert_v4_rejoin, 2026-10-08) has it on, and so did the 1218 21^3 re-run 5992; the
 * p1218_6b A/B (5969 / 5970) was neutral. */
#define ASM_WINDING_EJECT_DUPLICATES 1
/* With the certificate live (v3), the join phase may take the layer cut's own drops as join seams (the layer cut is
 * an inventory-time guess from the same evidence the certificate judges on the actual union). On noise + v3, 19 of
 * the 32 seams between the dragon band's big pieces were layer-cut drops. Experiment; 0 = F2's guard alone. 1 since
 * 2026-10-13, as production v4rejoin and the 1218 21^3 re-run 5992 (with ASM_WINDING_EJECT_DUPLICATES). */
#define ASM_REPAIR_HIERARCHY_LAYER_CUT_REJOIN 1
/* ... and from the START of the reduction (ahb_rejoin_layer_cut_start): every
 * union holding a layer-cut drop must close it while the certificate judges
 * the union. The join-phase rejoin cannot reach a drop whose two sides merged
 * earlier through other seams: PHerc1203 z-tall piece 997 (user-marked
 * 2026-10-06) kept seams 35523/35799/38316 open after a round-6 merge -- true
 * continuations in the CT, cut in turn by ONE witness (layer pair
 * 33973-33974, two wraps touching) by the largest centroid-radius step on a
 * steep sheet, while that contact stayed in the piece as a fused wall.
 * Experiment; 0 = off. */
#define ASM_REPAIR_HIERARCHY_LAYER_CUT_REJOIN_START 0
/* ... and relate's CROSS-WRAP vetoes (the unimodality gate) likewise: on the
 * PHerc1203 z-tall centroid strip (region 700) 514 vetoed seams stay open
 * inside the piece and 265 separate it from ~100 neighbouring pieces
 * (18.5 cm^2). Experiment (2026-10-06, user: "straighter and tighter");
 * 0 = vetoes stay vetoed. */
#define ASM_REPAIR_HIERARCHY_CROSSWRAP_REJOIN_START 0
/* (2026-11-04, vesuvius-c-4c; the user: "We should really, really, trust that adjacency and try to hold it ... we have
 * let our distortion stomp on mesh connectivity", then "implement fix for over-cautious rejection of meshes based on
 * distortion") HOLD THE DISTORTION VETOES. A seam relate rejected ONLY by comparing the two charts' independent
 * flattenings -- the unimodality gate (ASM_REL_CROSSWRAP) or the isometry gate / the bridge premium (ASM_REL_WEAK) --
 * whose witnesses form an ordered source run along both boundaries (ASM_CONT_SOURCE: the two meshes continue each other
 * across the cube face) and meet edge to edge in 3-D (median pair distance within ASM_SEAM_TOLERANCE_VOX, median
 * off-surface offset within ASM_TANGENCY_MAX_VOX) is an obligation from the start of the reduction, like an accepted
 * seam. Whether a union holding it stacks two wraps is judged in 3-D by the stacked-layer certificate, which ejects the
 * cheaper chart of a fused wall (ASM_WINDING_EJECT); without the certificate nothing is held. Not this class: tangency
 * contacts, recorded tears, short seams (the length gate is no distortion test), cleaning-loop and layer-cut drops
 * (their own switches above). Measured on the PHerc1203 core crop (job 31467, 2026-11-04): relate rejected 10,139 pairs
 * by unimodality and 1,318 by isometry at median 3-D gaps of 0.88 / 1.66 vox (accepted pairs 0.57); the final sheet
 * left 59% of their seam length broken; 75% of the assembler's compute went to 2,076 joins the flat layout refused, and
 * 76% of the overlaps that refused them lay between charts with no usable relation.
 * DEFAULT 1 (the user, 2026-11-04 ~17:45 EST, after the PHerc1203 core-crop eyes test of the 16 differing joins: "Held-vetoes
 * looks better to my eyes"; then "Yes" to the engine of record). Crop A/B against the record's deterministic output:
 * largest piece 82.6M -> 136.7M vox^2, A50 2.39M -> 5.40M, area in pieces >= 1M 56.5% -> 67.3%, pieces 12,494 -> 11,112,
 * unresolved seams 16,031 -> 7,366; coverage (99.796%), overlaps (0) and passing-seam rms unchanged; recorded tears
 * 1,672 -> 7,356 (held seams that stay open are recorded); ejected area 14.6M -> 54.5M; wall 9,323 -> 16,470 s with
 * three crop runs sharing the box. VES_ASSEMBLY_HOLD_DISTORTION_VETOES=0 is the A/B control (the vetoes stay vetoed). */
#define ASM_REPAIR_HIERARCHY_HOLD_DISTORTION_VETOES 1
/* (2026-11-05, vesuvius-c-4c; PHerc0358 32^3 run 2's tear attribution, for the user via vesuvius-c-28) HELD NO-EJECT: a merge
 * whose every required interface seam is a distortion veto the hold made an obligation (ahb_hold_distortion_vetoes) is
 * refused instead of being certified by ejecting charts: the 3-D conflict confirms relate's veto, and each child keeps its own
 * joins. Run 2 (121,974 held): ~19k relate-accepted seams were torn with charts a held seam had pulled into a union the
 * certificate then ejected (65% of its 35,190 tears; the crop A/B the same, 70%). It was the default from 2026-11-05 (the
 * user: "Yes, it should use the fix.") until 2026-11-06, when the user judged the crop A/B's bakes: "the held-no-eject
 * trial is a no-go. results are visibly worse." So 0, the earlier record's behaviour byte for byte;
 * VES_ASSEMBLY_HELD_NO_EJECT=1 turns the rule on for an experiment (counts in held_no_eject.json while it is on). The hold
 * runs at a fresh start, so a resumed run has no seams it held itself and the rule does not act there. */
#define ASM_REPAIR_HIERARCHY_HELD_NO_EJECT 0
/* Layer-cut guard (assembler quality review 2026-10-05, with vesuvius-c-02's
 * dragon smoke-band arms): the sole-link rule never re-admits the layer cut's
 * own drops (ASM_REL_LAYER_CUT; from stage2b_layer_cut.csv for inventories
 * written before the bit). Re-admitted layer-cut drops reached 4 / 24 / 32
 * passing seams in the B / D / E arms, several the most-used join on 39-85
 * zero-winding witness paths. (E's new ~0-winding stacked pairs are not
 * from them: 6 of 8 remain with the guard, vesuvius-c-02's F arm; the
 * guard withheld 107 sole links there.) Under A/B against 0. */
#define ASM_REPAIR_HIERARCHY_LAYER_CUT_GUARD 1
/* Reconstruction re-gate (assembler quality review 2026-10-06, with vesuvius-c-02):
 * AsmContinuity_reconstruct skips a chart pair that already has a relation ("a
 * rejected measured proposal is still evidence"), but relate never pushes its
 * outright rejections into run->rels, and the reconstruction applies none of
 * relate's seam gates. So at the start of a bottom-up from an inventory every
 * reconstructed source hypothesis is judged: a pair relate rejected
 * (stage2_pairs.csv kept 0, beside the inventory) is withdrawn, and the rest
 * face relate's own gate sequence on their own samples (rigid rms, length,
 * isometry, unimodality). On the dragon smoke band reconstructed seams were
 * the necessary link of 2 of 5 non-core stacked (fused-wrap) layer pairs in
 * the E/F arms; B had 128 passing reconstructed seams inside pieces, 96 of
 * them for pairs relate rejected. Under A/B against 0. */
#define ASM_REPAIR_HIERARCHY_RECON_REGATE 0
/* A join-phase merge may release a failing seam that only the join phase made
 * required, when the pair still joins by a passing seam (ahb_measure). Off:
 * on PHerc0139 10^3 (r59 against r58) pieces 716 -> 708 but border
 * 1,017,662 -> 1,020,310 at equal coverage, a mixed result. */
#define ASM_REPAIR_HIERARCHY_JOIN_RELEASE 0
/* Phase 1 hands over to the join phase after a round that accepts under this
 * fraction of its plans (0 = run phase 1 to convergence). */
#define ASM_REPAIR_HIERARCHY_HANDOVER_ACCEPT 0.25
/* In the join phase an ejection may remove at most this fraction of the
 * smaller child's area (0 = a join certifies whole or is refused). */
#define ASM_REPAIR_HIERARCHY_JOIN_EJECT_FRACTION 0.02
/* A join-phase rigid fit whose contact exceeds this fraction of the smaller
 * side is refused as stacked without a correction (ahb_join_stacked). */
#define ASM_REPAIR_HIERARCHY_JOIN_STACKED 0.25
/* In both phases, a rigid fit whose contact exceeds this fraction of the
 * smaller side is decided on its rigid state without band solves (its
 * ejection accepted when ahb_eject_ok, else refused as stacked; 0 = off).
 * E20, 2026-10-05: corrections that changed nothing were 51-66% of correction
 * time (PHerc1203 cand1/umbcand1, PHerc0343 dragon/dragon21); the rigid
 * contact fraction separates them (p50 0.035 vs 0.002 for corrections that
 * resolved a conflict) and at 0.1 covered 17-18% of correction time for
 * 0 / 0.041 M of 36.3 / 234.6 M accepted area (cand1 e18, dragon e17). */
#define ASM_REPAIR_HIERARCHY_STACKED_RIGID 0.1
/* Cap on a join-phase correction's base allowance, seconds (ahb_allowance): no
 * accepted join on PHerc0139 10^3 r55 took longer than 15.2 s. */
#define ASM_REPAIR_HIERARCHY_JOIN_ATTEMPT_SEC 16.0
/* Finalize reserve and finisher window of the bottom-up case per million
 * source faces (measured: aligned 21^3 tail 2.02 s, bottom-up 10^3
 * finisher 1.8 s; bottom-up 21^3 select, pack, store and audit 2,004 s
 * for 733.6 Mfaces, 2.73 s, 2026-09-27); the fixed windows remain the
 * minimum. */
#define ASM_REPAIR_HIERARCHY_FINALIZE_SEC_PER_MFACE 3.0
#define ASM_REPAIR_HIERARCHY_JOIN_SEC_PER_MFACE 2.0
/* The join window is at least this share of the work before the finalize
 * reserve (ahb_deadlines); 0 leaves phase 1 everything it does not hand over.
 * Under A/B at 0.35 (bin_r63/r64) on PHerc0343_c 10^3, where phase 1 took
 * 1,347 of 1,800 s and joins 147 s; off until it is measured. */
#define ASM_REPAIR_HIERARCHY_JOIN_SHARE 0
/* Stall rule of the bottom-up corrections (AsmRepairOpts.stall_steps): a
 * fitting or clearance phase ends after this many accepted steps whose best
 * endpoint lost no bad face or failing seam and no continuous defect by the
 * ratio. Escalated retries run without it. 2 since 2026-10-13 (was 3): on three 1218 rung inventories a window of 2
 * cut the bottom-up by 25-34% at equal pieces and passing seams (5472 / 5473: join 780 -> 523 s, refused attempt work
 * -49%, passing 4,432 -> 4,421); a window of 1 costs quality. The 1218 21^3 re-run 5992 ran with 2. */
#define ASM_REPAIR_HIERARCHY_STALL_STEPS 2
/* The exact ejection cover (2026-10-13; the user: "Do both those potential side opportunities"): a join's conflicts
 * are covered at the minimum total removal cost on every bipartite component (a min cut) instead of greedily; odd
 * cycles keep the greedy. VES_ASSEMBLY_EXACT_COVER=0|1 overrides it for an A/B. 0 until the rung A/B. */
#define ASM_REPAIR_HIERARCHY_EXACT_COVER 0
#define ASM_REPAIR_HIERARCHY_STALL_RATIO 0.02
/* A core refused on geometry is paired again with its anchor's successor
 * only when a chart of it within this many voxels of where the refused
 * pose landed the core has moved or arrived since (ahb_no_news). */
#define ASM_REPAIR_HIERARCHY_NEWS_MARGIN 32.0
/* 1: the bottom-up case joins roots along optional source seams by a second
 * pairwise reduction (the join phase, nothing ejected); 0: the cluster
 * finisher (acf_solve over whole clusters of roots), which put 579M faces in
 * one field at PHerc0139 21^3. */
#define ASM_REPAIR_HIERARCHY_JOIN_PHASE 1
/* The bottom-up finish's packing allowance per million source faces (at least
 * the regional cases' 60 s); a cap, not a wait. */
#define ASM_REPAIR_HIERARCHY_PACK_SEC_PER_MFACE 0.5
/* Charts the final region pack may leave out of the layout, one per retry, when it refuses
 * them (metric_regression) instead of failing the case (2026-10-05, PHerc1203 8x14x14). */
#define ASM_REPAIR_HIERARCHY_PACK_DROPS 8
/* Widest correction band, in required-seam hops from a conflict. Conflicts
 * are local; a band never needs the whole of a large union. */
#define ASM_REPAIR_HIERARCHY_BAND_HOPS 16
/* Widening a correction that did not improve (2026-10-12). On the PHerc0800
 * 21^3 resume (job 1151), refused_contact corrections took 252k of 323k
 * attempt-seconds. 88% ended at band level 1, stalled or out of budget,
 * because a wider band ran only after the narrower one had cut the conflict
 * count. Their rigid contact was a median 3.8% of the smaller side: slivers
 * and loop closures, not stacked wraps. A level that does not improve now
 * widens up to WIDEN_ON_STALL more times (VES_ASSEMBLY_WIDEN overrides it;
 * 0 restores the old ladder byte for byte). When widening is on, the first
 * level of a correction without forced charts keeps WIDEN_FIRST_SHARE of the
 * budget, so the wider bands have time. OFF (0) since 2026-10-12: neutral on PHerc0139 4x5x5 (no stalls to
 * widen) and the user's call ("the widen has never worked well"); an A/B must show a gain before it returns. */
#define ASM_REPAIR_HIERARCHY_WIDEN_ON_STALL 0
#define ASM_REPAIR_HIERARCHY_CONTACT_PROGRESS 1.0e-3 /* retained working iterate: meaningful overlap-area reduction at unchanged source/cut/obligation counts; never an admission tolerance */
/* (2026-11-03, engines of record) the contact-area tie-break above orders the hierarchy's working iterates when this is 1
 * (VES_ASSEMBLY_CONTACT_PROGRESS_PREFERENCE=0|1 overrides it; 0 = the unified engine's u6 order: complete, larger certified
 * parent, fewer conflicts, no residual magnitude breaking a tie). ON since the A/B on the PHerc1203 core crop (29217's
 * settings): its first pass fuses more wraps (24 fused walls vs 7), but after the fused-wall cut both have 0 and one duplicated
 * surface, and ON tears 4.55% fewer seams (1,931 vs 2,023) with a 0.48% larger largest piece; the CT bakes show the gaps
 * pushed out a little, no errors. The user: "I vote for keeping it." */
#define ASM_REPAIR_HIERARCHY_CONTACT_PROGRESS_PREFERENCE 1
#define ASM_REPAIR_HIERARCHY_WIDEN_FIRST_SHARE 0.5
#define ASM_REPAIR_COMPONENT_FRAME_GAP 65536.0
/* Dimensionless singular-value comparison allowance. Packing subtracts large
 * encoded coordinates; a few last-place bits must not drop a whole face from
 * an area percentile. This is far below source float precision. */
#define ASM_METRIC_ROUNDOFF 1e-8
/* User-directed four-voxel seam policy (2026-09-21): shared by admission,
 * repair constraints and the independent audit. Raster pitch is not this bound. */
#define ASM_SEAM_TOLERANCE_VOX 4.0
/* Cross-segment assembly (asm_segment_join.c, 2026-11-05, vesuvius-c-4c; the user via vesuvius-c-28: "yes 4c should own
 * cross-segment assembly"). Adjacent z-segments share this many cube rows, meshed ONCE (the same cube mesh files in
 * both piles): a segment's lower band is its lowest rows, its upper band its highest, and an upper band and a lower
 * band over the same rows face each other across a boundary. */
#define ASM_SEGJOIN_SHARED_ROWS 2
/* A piece pair across a boundary is fitted from at least this many matched vertices (cube mesh vertices sit about
 * 1 vox apart, so ~200 vox^2 of shared sheet), and joined only with at least as many INTERIOR matches: vertices held
 * by one piece on each side. A vertex held by two pieces of one segment lies on that segment's cut between them, so
 * a pair matched only along such a line touches across a cut and would rejoin what the segment cut apart. */
#define ASM_SEGJOIN_MIN_MATCHES 200
/* The matched points' narrower principal extent (sqrt(12 lambda_min), the width of a uniform strip), vox: a
 * conditioning guard against a nearly collinear support. A full cube row of overlap is ~128 vox. */
#define ASM_SEGJOIN_MIN_EXTENT_VOX 8.0
/* Acceptance: the rigid fit's RMS within ASM_SEAM_TOLERANCE_VOX (the shared seam bound) and its 95th percentile within
 * this multiple of it; the same RMS bound decides whether a join off the layout's spanning tree agrees with it. */
#define ASM_SEGJOIN_P95_FACTOR 2.0
/* A join's evidence for the spanning tree: matches / max(RMS, this floor), vox: below the floor every fit is equally
 * good, and more matches win. */
#define ASM_SEGJOIN_RMS_FLOOR_VOX 0.25
/* 1: a pair past the RMS / p95 bounds is still joined, as STRAINED: its matches are the same vertices of the same cube
 * meshes, so the connection is certain and only the two segments' flattenings disagree non-rigidly over the shared rows
 * (0358 C4 split, T1 2026-11-05: 4 of the 14 monolithic pieces spanning both halves were lost to rigid misfits of
 * 6.6-26 vox RMS over 2,000-21,000 interior matches). 0 refuses such pairs (the design note's first rule). A tear is
 * measured against each join's own best rigid fit either way. The default is the user's decision (2026-11-05, to
 * vesuvius-c-28's "Should strained joins be on by default for cross-segment assembly?": "yes"). */
#define ASM_SEGJOIN_JOIN_STRAINED 1
/* (2026-11-03, bottom-up speed lane, vesuvius-c-4c) A join restoration's seam closure stalls when ASM_CLOSURE_STALL_RUN
 * consecutive accepted iterations each cut a closure violation still above ASM_SEAM_TOLERANCE_VOX by less than the
 * fraction ASM_CLOSURE_STALL_RATIO (apr_closure_stalled; opts.closure_stall). The closure violation is the worst
 * witness residual's excess over the seam tolerance (apr_closure_violation), so a run counts only while the worst
 * residual is above about twice the tolerance. On the PHerc1203 core crop's 157 traced closures (29115, 29227, 31251)
 * it stops 78 of 133 that ended partial and none of the 24 that qualified; the one qualified closure that slowed did
 * so at an excess of 0.46 vox, below that floor, and then closed. A stopped closure ends partial, and a partial
 * restoration is never adopted. The default is ASM_REPAIR_CLOSURE_STALL (with the give-up). */
#define ASM_CLOSURE_STALL_RATIO 1e-3
#define ASM_CLOSURE_STALL_RUN 2
/* The LAYER ASSEMBLY (sheet_assemble --layer-assembly-case, asm_repair_layers.inc, 2026-10-20): charts are grouped
 * along the inventory's seam relations (original cuts, relate's joins, then SHORT and WEAK evidence), refusing any
 * union that would put two charts the layer probes found STACKED into one group, and each group is flattened
 * JOINTLY by one symmetric-Dirichlet SLIM whose seam term is the audit's own witness rows.  The user (2026-10-20):
 * "glue if it makes sense and just fix the distortion afterwards ... what is important is getting a preliminary
 * flattening with correct, LARGE chart geometry, and no welds".  So only a seam the solve cannot close, or two
 * charts landing on top of each other, splits a group; metric excursions and small overlaps are recorded for the
 * follow-up distortion pass.
 *   STACK_HITS / STACK_VOX: a layer pair with at least this many probe hits at a median distance of at least this
 *     many voxels is stacked material (two wraps, or a duplicate surface): never one group.  Fewer hits are probes
 *     grazing a neighbour's rim; a closer median is the trim gap of a seam, not a second surface.
 *   OVERLAP_VOX / OVERLAP_FRACTION: two different charts of one group whose flattened material overlaps by at least
 *     max(OVERLAP_VOX, OVERLAP_FRACTION x the smaller chart's area) are stacked material joined through some path
 *     (measured on PHerc0358 4x5x5: such pairs carry relate's CROSSWRAP verdict or no relation, 200-1300 triangle
 *     pairs each): a cannot-link, and the group is regrouped along its own joins.  Smaller overlaps wait for the
 *     follow-up pass.
 *   SEAM_WEIGHT: the seam term's weight per voxel of witness arc against the symmetric Dirichlet energy per vox^2
 *     of face area (4 at isometry).  Closing an r-voxel residual by stretch costs ~4 r^2 whatever the patch size;
 *     the seam term charges SEAM_WEIGHT * arc * r^2, so a 50-voxel seam is ~125x cheaper to close than to keep.
 *   SLIM_ITERS / SLIM_TOLERANCE: global steps per solve, and the decrease of the energy above its isometric floor
 *     (4 x area) relative to that excess that ends one: a preliminary flattening, closed seams and every face
 *     oriented, not the converged polish.
 *   PROXIMAL: the global step's proximal diagonal, a fraction of the matrix's mean diagonal (the SLIM system is
 *     singular along a common translation).
 *   POSE_SWEEPS: Gauss-Seidel sweeps of the rigid pose relaxation that seeds each group.
 *   ROUNDS: verify-and-regroup rounds before a still-contested group's charts stand alone. */
/* Relate's vetoes, joinable LAST (2026-10-20, the user: "Deal with the bigger pieces"): the layer cut's drops (class 4;
 * the bottom-up takes them back as join seams under its stacked-layer certificate, ASM_REPAIR_HIERARCHY_LAYER_CUT_REJOIN
 * 1) and the unimodality gate's cross-wrap vetoes (class 5; the bottom-up's CROSSWRAP_REJOIN_START experiment), each
 * under the stacked cannot-links and the glue's own seam and overlap verification.  On PHerc0358 4x5x5 a sixth of the
 * big pieces' true boundary touches another piece, across such vetoes or stacked layers. */
/* The stacked guard defers to the bottom-up's stacked-layer certificate (2026-10-20, the user: "and also the one-fold
 * join"): a union holding a layer-probe stacked pair proceeds when AsmWinding_union finds only folds (about pi) or turns
 * (about 2 pi k) between its stacked pairs -- no fused wall, duplicated surface, wrap shortcut or unreached pair.  The
 * overlap cannot-links of the regrouping rounds stay absolute.  PHerc0358 4x5x5 (clip-at-box meshes): of the 69 joins the
 * blanket guard refused, 68 fuse two wraps under the certificate and one is a fold.  0 = refuse every stacked pair. */
#define ASM_LAYER_STACK_CERTIFICATE 1
#define ASM_LAYER_JOIN_LAYER_CUT 1
#define ASM_LAYER_JOIN_CROSSWRAP 1
#define ASM_LAYER_STACK_HITS 5
#define ASM_LAYER_STACK_VOX 2.0
/* The contact split (2026-10-21; asm_contact_split.h).  A chart that shares a seam with a chart it is also stacked on
 * crosses a contact (two wraps merging into one band); the layer assembly plans the part of it to move to the piece
 * that owns the rest of the contact, and the next inventory splits it there.  General: no scroll, box or chart is
 * named; the stacked reach follows the local layer spacing the inventory measures (chart_layer_d, else the run's).
 *   ASM_CONTACT_SPLIT            1: the layer assembly writes the plan (contact_split_faces.txt)
 *   ASM_CONTACT_STACK_MIN_VOX    a surface along a vertex's normal nearer than this is the seam, not a stack
 *   ASM_CONTACT_STACK_REACH      ... and farther than this many local layer spacings is not this contact
 *   ASM_CONTACT_STACK_COS        "along the normal": |offset . n| >= this x |offset|
 *   ASM_CONTACT_MIN_PART_AREA    both parts of a split at least this (vox^2)
 *   ASM_CONTACT_MIN_SEEDS        stacked vertices needed to plan a split
 * PHerc0358 centred 4x5x5: 134 of 246 refused joins had a chart pair both seamed and stacked, 0 of 1,372 joins. */
#define ASM_CONTACT_SPLIT 1
#define ASM_CONTACT_STACK_MIN_VOX 2.0
#define ASM_CONTACT_STACK_REACH 1.5
#define ASM_CONTACT_STACK_COS 0.8
#define ASM_CONTACT_MIN_PART_AREA 30.0
#define ASM_CONTACT_MIN_SEEDS 3
#define ASM_CONTACT_MIN_FREE_FRACTION 0.05   /* the crossing chart's free share at least this */
#define ASM_CONTACT_BALL_MAX 64
#define ASM_CONTACT_LAYER_D_FALLBACK_VOX 12.0
#define ASM_LAYER_OVERLAP_VOX 100.0
#define ASM_LAYER_OVERLAP_FRACTION 0.25   /* 0.02 split 29 duplicate-fringe pairs (2-22% of the smaller chart, at
                                           * CROSSWRAP or reconstructed seams) on PHerc0358 4x5x5 and cost groups
                                           * like 130k + 120k; the three stacked pairs there covered 30-84% */
#define ASM_LAYER_SEAM_WEIGHT 10.0
#define ASM_LAYER_SLIM_ITERS 16
#define ASM_LAYER_SLIM_TOLERANCE 1e-3
/* (2026-10-29, the user: implement Shen et al. "Progressive Embedding", then if needed Du et al. "Lifting Simplices to
 * Find Injectivity") Measured on PHerc0306B 32^3: the group SLIM's step was held at 0.8 x the first face-inversion root
 * of ANY face -- step alpha 1e-4..2e-3 in the 67 groups of >= 1000 charts that gave 85.5% of the first pass's dropped
 * seams, 99.85% of them from solves stopped unconverged at the iteration cap.  PE (1): when a face would invert before
 * the full step, the step is taken at 1, 1/2, ... (PE_HALVINGS tries above the flip bound) with its inverted faces
 * repaired by progressive embedding in local patches (src/flatten/progressive_embedding.h); a repaired step stands only as
 * an energy decrease inside the source band, else the original search runs.  SLIM_LOG_VERTICES: solves this large log
 * what limited their steps ("[layer slim]"). */
#define ASM_LAYER_PE 1
#define ASM_LAYER_PE_HALVINGS 8
#define ASM_LAYER_SLIM_LOG_VERTICES 50000
/* (2026-10-29) the guarded source solve starts from the refused ordinary proposal rather than the glued layout (see
 * ala_source_solve, ala_group_source_near) when the proposal closed the group's seams: at least one active seam, at most
 * WARM_SEAM_FAIL of them failing, every face oriented.  A proposal that closed no seam (none active) restarts exactly from
 * the glued layout. */
#define ASM_LAYER_SOURCE_WARM_START 1
#define ASM_LAYER_SOURCE_WARM_SEAM_FAIL 0.02
/* Certify the ordinary private proposal first; only refused source/seam
 * proposals need the barrier solve. These steer/bound that work without
 * changing the hard face, chart, canonical seam or material-contact gates.
 * PHerc0358 C4 min100/min0: all source/chart metrics pass and every baseline
 * seam between qualified charts is retained (2026-10-25, assembly v8). */
#define ASM_LAYER_SOURCE_BARRIER_WEIGHT 0.05
#define ASM_LAYER_SOURCE_BARRIER_INNER_RADIUS 0.10
#define ASM_LAYER_SOURCE_BARRIER_OUTER_RADIUS 0.25
#define ASM_LAYER_SOURCE_BARRIER_ROUNDOFF_MULTIPLIER 4
#define ASM_LAYER_SOURCE_SLIM_ITERS (4*ASM_LAYER_SLIM_ITERS)
#define ASM_LAYER_SOURCE_CERTIFICATE_BLOCK 8
/* (2026-11-04, the user: "Fix both issues with the record engine": the SLIM work cap stood in for convergence.)
 * CONVERGED_BLOCKS: a source solve whose energy decrease is already under SLIM_TOLERANCE (converged) and whose
 *   certificate refuses gets this many more CERTIFICATE_BLOCK blocks, then ends converged-unqualified instead of running
 *   to its iteration budget: the refusal is a property of the minimum, not of unconvergence.  Measured on the PHerc0358
 *   10^3 tenc box: the 255-chart group ran all 64 iterations for an energy change of 8,374,978 -> 8,374,794 (0.002%)
 *   and reported converged 0.  0 = the old rule (blocks until the budget).
 * SLIM_EXTEND: a solve that reaches its iteration budget still decreasing above SLIM_TOLERANCE continues, one budget
 *   at a time, up to SLIM_EXTEND budgets more (the ceiling is reported as cap_stopped); 0 = stop at the budget, the
 *   old rule.  The 10-29 first-pass tears were 64-cap solves that had not converged.  VES_ASSEMBLY_SLIM_CONVERGED_STOP=0
 *   and VES_ASSEMBLY_SLIM_EXTEND=0 restore the old rules for an A/B (VES_ASSEMBLY_SLIM_CONVERGED_STOP=<blocks> and
 *   VES_ASSEMBLY_SLIM_EXTEND=<budgets> switch them on over a 0 default).  Only the layer assembly's group solves set
 *   these (asm_repair_layers.inc); the grow-join's and the hybrid re-flatten's solves keep their own rules.
 *   MEASURED 2026-11-04 on the PHerc0358 10^3 tenc box (first pass, the seam test on, the cleaner's restoration on;
 *   G:/Vesuvius/experiments/2026-11-04_record_fixes/runs): the reporting alone changes nothing (fix0 == the old engine
 *   byte for byte).  CONVERGED_BLOCKS 1 stopped the four big groups at 16-24 iterations (295 -> 83 s) but the group
 *   around chart 969, a stacked S-fold, split 10 charts (70,620 vox^2, under the display minimum) off the second piece
 *   where the 64-iteration solve had kept them: the 1e-3 tolerance declares convergence long before the cap's layout
 *   is reached.  SLIM_EXTEND 8 extended 704 small groups (up to 360 iterations, SLIM 1,121 -> 1,603 s) and closed the
 *   seam 969-1269 that the capped solve tore, laying chart 1269 against 1288 along an edge where their material is
 *   21 vox apart (merger test 258 jumps, two over 48 vox).  Both together did the same.  So the budget is REPORTED
 *   (cap_stopped, converged_unqualified in the ledger) and the two rules wait for a convergence test tight enough to
 *   match the capped layouts: set them by the env switches for that study. */
#define ASM_LAYER_SOURCE_CONVERGED_BLOCKS 0
#define ASM_LAYER_SLIM_EXTEND 0
/* (2026-11-04, the tolerance study, vesuvius-c-61) the settled test's other two parts, for the layer assembly's group
 * solves: a solve counts as converged only when, besides the energy drop under ASM_LAYER_SLIM_TOLERANCE of the excess,
 * its accepted step moved no vertex more than ASM_LAYER_SLIM_MOVE_TOL layout units and the proxy predicts a full-step
 * decrease under ASM_LAYER_SLIM_PREDICTED_TOL of the excess.  0 = that part off (the energy test alone, the record's
 * rule).  VES_ASSEMBLY_SLIM_MOVE_TOL=<units> / VES_ASSEMBLY_SLIM_PREDICTED_TOL=<fraction> switch them for an A/B;
 * VES_ASSEMBLY_SLIM_TRACE=<dir> writes the study's per-iteration traces (analysis only).
 *   MEASURED 2026-11-04 on the PHerc0358 10^3 tenc box (G:/Vesuvius/experiments/2026-11-04_slim_tolerance): the
 *   record's capped layouts are not converged but mid-crawl. Traced with the extension to 5 budgets and a 0.001 move
 *   tolerance, of the 140 guarded solves that reach the 64 cap the capped layout is a median 1.9 units from where
 *   the solve ends, 91 of them over 1 unit and 42 over 4 (max 34); past the cap they crawl at a mean step 0.58, a
 *   predicted decrease of 4e-5 of the excess and 0.01 units per iteration, 111 of them to the 320 ceiling. So the
 *   energy test alone (the converged-stop of ASM_LAYER_SOURCE_CONVERGED_BLOCKS) stops 1,225 of 3,268 solves early
 *   and saves 48% of the SLIM seconds, but at up to 6.6 units from the capped layouts (the stacked fold at chart 969
 *   at iteration 16: its split of 10 charts). The tight test (0.02 units, 1e-3 of the excess) saves 16% of the SLIM
 *   seconds at under 1.3 units; run (arm cs1), it leaves the big groups on the cap, saves nothing in wall time
 *   (1,083 vs 1,086 s), and its 35 converged-unqualified stops move one 78-face chart (22002) into a piece of its
 *   own. The medium test (0.05 units, 1e-3; arm cs2) saves 21% of the SLIM seconds and 13% of the wall time (946 vs
 *   1,086 s) with the fold, the seam and the merger test as the record's, but its 48 converged-unqualified stops
 *   move a 287-face chart (9784, 2,630 vox^2) out of its 71-chart piece into a piece of its own and its pack differs
 *   by two tiny split charts; layouts within 2.1 units of the record's. Hence 0 and 0: the cap is a stop point
 *   inside a crawl, and the way to a converged solve is a step that does not grind against the metric barrier (the
 *   guarded solves' line search rejects 160+ steps in 64 iterations) plus a contact split that decides the fold's
 *   tear by its material evidence rather than by the overlap that survives at the cap.
 */
#define ASM_LAYER_SLIM_MOVE_TOL 0
#define ASM_LAYER_SLIM_PREDICTED_TOL 0
#define ASM_LAYER_PROXIMAL 1e-7
#define ASM_LAYER_POSE_SWEEPS 8
#define ASM_LAYER_ROUNDS 8
/* The follow-up pass on glued groups that still hold a chart outside the metric certificate or in contact:
 *   POLISH_ROUNDS / POLISH_ITERS / POLISH_TOLERANCE: rounds of warm joint SLIM from the glued layout to
 *     convergence (the polish keeps the glued layout whenever it would open a seam);
 *   EVICT_AREA: a chart up to this area still on top of a neighbour, or with under 99% of its area inside the
 *     25% band, leaves its group -- only where the group stays one piece without it (no part over this area
 *     cut off).  PHerc0358 4x5x5's overlaps after the glue were 388 vox^2 over 37 pairs, mostly charts of
 *     150-750 vox^2 resting on a neighbour. */
#define ASM_LAYER_POLISH_ROUNDS 2         /* (2026-11-16, the user: "get the stupid final polish step on"; was 0 since 10-20:
                                           * 145 s of warm SLIM on PHerc0358 4x5x5 moved metric charts 44 -> 35 and overlap
                                           * 9.3k -> 8.3k vox^2 -- SLIM has no contact term).  At 32^3 nearly half the glue
                                           * solves stop at their iteration cap (c42 slab a: 17,413 of 36,367), so the
                                           * converged polish is the first fix; a second round only re-solves the groups an
                                           * eviction changed.  VESUVIUS_LAYER_POLISH_ROUNDS (a digit) overrides, for an A/B. */
#define ASM_LAYER_POLISH_ITERS 40         /* 150 took 253 s on the three largest PHerc0358 4x5x5 groups */
#define ASM_LAYER_POLISH_TOLERANCE 1e-5
#define ASM_LAYER_EVICT_AREA 3000.0
/* A chart that ends alone with a leaf outside the metric certificate is solved by the same SLIM alone, its intra-chart
 * cuts as its only seams: such a leaf is often the inventory's Tutte disc (its own SLIM was not certified and the seed
 * stood; PHerc0358 4x5x5 fast inventory: 25 lone charts with under half their area in the 25% band, 657k of the box's
 * 658k strict faces).  SOLO_ITERS / SOLO_TOLERANCE as SLIM_ITERS / SLIM_TOLERANCE. */
/* The qualification pass (cheap cuts at chart granularity, 2026-10-20): at most FIX_ROUNDS rounds of cutting out the
 * charts that keep a glued piece outside the audit's geometry certificate, each followed by a warm converged solve
 * (POLISH_ITERS / POLISH_TOLERANCE) of the pieces that failed. */
#define ASM_LAYER_FIX_ROUNDS 3
/* In the qualification solves, a face outside [1 - FIX_FACE_BAND, 1 + FIX_FACE_BAND] (inside the audit's 25% band) weighs
 * FIX_FACE_WEIGHT times its area: SLIM weighs faces by area, and PHerc0358 4x5x5's charts left outside the certificate
 * after a converged solve kept 99.6-99.997% of their area inside the band -- a few slivers of 0.01-0.4 vox^2 each that
 * cost the energy nothing.  Metric failures are cut out only from round FIX_METRIC_ROUND on. */
#define ASM_LAYER_FIX_FACE_BAND 0.2
#define ASM_LAYER_FIX_FACE_WEIGHT 1000.0
#define ASM_LAYER_FIX_METRIC_ROUND 2
/* The pass cuts a chart out for a GROSS metric failure (the user, 2026-10-20, of the 88 charts the per-face certificate
 * had cut out: "genuinely, they look fine" -- their faces outside the 25% band were 0.17% of their area, most charts
 * failing on one to four well-shaped faces at sigma 1.27 or 0.74, the worst keeping 98.4% of their area in the band)
 * and for ANY overlap:
 *   FIX_W25 / FIX_W10: more than 1 - FIX_W25 of the chart's area outside the 25% band, or less than FIX_W10 within 10%
 *     (an unflattened seed: the Tutte discs had under 15% in the band);
 *   FIX_OVERLAP_VOX / FIX_OVERLAP_FRACTION: an overlap pair of more than FIX_OVERLAP_VOX vox^2 covering at least this
 *     share of the smaller chart.  v19 (2026-10-20): 0 / 0 = every measured pair, so the selection is overlap-free;
 *     v18's 100 vox^2 / 5% left PHerc0358 4x5x5's selection with 9 pairs (7,472 triangle pairs, 1,800 vox^2, each
 *     under 5% of its smaller chart) -- two surfaces on one place of the sheet is not a distortion to defer;
 *   FIX_SOLVE: 0 = no re-solve after the cuts (removing a chart leaves the rest of its piece's layout as it was) and
 *     one round; 1 = the weighted converged solves and rounds above.
 * Lesser metric excursions stay glued and are recorded for the follow-up pass. */
#define ASM_LAYER_FIX_W25 0.98
#define ASM_LAYER_FIX_W10 0.80
#define ASM_LAYER_FIX_OVERLAP_VOX 0.0
#define ASM_LAYER_FIX_OVERLAP_FRACTION 0.0
#define ASM_LAYER_FIX_SOLVE 0
/* (2026-11-16, the user: "Go debug the current output on the pipeline (layer assembly)", then "Do 2." = make the 32^3
 * layer assembly qualify; vesuvius-c-fd; record D:/vesuvius/experiments/2026-11-16_layer_assembly_debug) The audit's
 * residue on the PHerc0358 c42 slabs (296.7 M faces each) is what no pass targets:
 *   - sliver faces in glued pieces: 5,110 strict faces in 2,424 charts, the median bad chart 99.95% inside the 25% band,
 *     never gross, so never re-solved (the follow-up polish is off).  FIX_SOLVE alone: 5,110 -> 4,134;
 *   - overlaps the face-level trim keeps for a seam (2,299; 303 chart pairs at the audit, 36% of the area at class-5
 *     CROSSWRAP|WEAK joins).
 * FIX_SLIVERS (1): the weighted re-solves (implies FIX_SOLVE) take every glued piece holding a chart outside the metric
 *   certificate, not only gross ones -- a sliver chart is re-solved, never cut for it -- and lone charts are solved alone
 *   with the same face weights.
 * FIX_SEPARATE (1): an overlap pair the trim leaves inside one glued piece (kept for a seam, nothing removed, a partner
 *   trim rolled back) becomes a cannot-link of the qualification, separated by the glue rounds' minimum cut
 *   (ala_cut_cannot_links: crosswrap and weak joins are the cheapest); a closing round measures the last re-solves'
 *   overlaps the same way, without a re-solve.  This cuts joins (recorded tears): every run reports them
 *   (qualification.separation_joins_cut) and they go to the user with its numbers.
 * (2026-11-16 ~14:50 EST, the user to vesuvius-c-16 on the FIX_SOLVE result: "so... change the band! obviously the band we
 * fix on should be the same as the band we reject on, jesus. and then get the stupid final polish step on. Make the layer
 * assembly pass. We were using the layer assembly for *reasons*. We are NOT going back to the bottom-up pass.")  Both ON by
 * default (lqa2), with the follow-up polish (ASM_LAYER_POLISH_ROUNDS); "0" in VESUVIUS_LAYER_FIX_SLIVERS /
 * VESUVIUS_LAYER_FIX_SEPARATE turns each off for an A/B. */
#define ASM_LAYER_FIX_SLIVERS 1
#define ASM_LAYER_FIX_SEPARATE 1
/* (2026-11-16, lqa3, vesuvius-c-16; the user: "obviously the band we fix on should be the same as the band we reject on")
 * The audit refuses a chart for a face outside the 25% band OR for under 95% of its area inside the 10% band
 * (asm_audit.c; the chart certificate apa_chart_metric).  lqa2's qualification solves weighed only faces past the margin
 * band (FIX_FACE_BAND), so a chart refused on the 10% rule alone gave its solve nothing to move: on PHerc1545 10^3, 20 of
 * the 23 charts lqa2 left refused failed only that rule, and of the 81 fix solves that left a refused chart 42 "converged",
 * many in one iteration, while 39 stopped at the polish's 40-iteration cap.
 *   FIX_BAND10 (1): in a chart under 95% of its area inside the 10% band (no connection ratio: that certificate has no
 *     10% rule), the qualification solve also weighs every face outside the 10% band FIX_FACE_WEIGHT times its area
 *     (ala_fix_chart_weights).  VESUVIUS_LAYER_FIX_BAND10=0 turns it off for an A/B.
 *   FIX_ITERS: the qualification solves' iteration cap (they had POLISH_ITERS); a converged solve still stops at
 *     POLISH_TOLERANCE, so only a solve still moving uses more. */
#define ASM_LAYER_FIX_BAND10 1
#define ASM_LAYER_FIX_ITERS 200
/* (2026-11-16, lqa4, vesuvius-c-16) FIX_BARRIER_AUDIT (1): in a qualification solve, every face of a chart the certificate
 * refuses gets the source barrier of the audit's 25% band (ASM_LAYER_SOURCE_BARRIER_OUTER_RADIUS), also a face that starts
 * inside the 10% band (elsewhere INNER_RADIUS holds it there).  The chart guard (ala_source_preserved) still keeps every face
 * of the chart inside 25% and 95% of its area inside 10% -- the audit's own rule.  lqa3 on PHerc1545 10^3 left 5 strict faces
 * in 3 certified leaves (sigma 0.61-1.43) that no glue, polish or qualification solve moved: their neighbours were held in
 * the 10% band, so the distortion had nowhere to go.  VESUVIUS_LAYER_FIX_BARRIER_AUDIT=0 turns it off for an A/B.
 * (lqa6: OFF by default, measured.)  It did not move those three charts (their solves' steps stayed 0 long; the local step
 * of lqa5 is what moved them), and on PHerc1545 10^3 it cost five certified leaves their 10%-band area (81-95%, against
 * 96-100% without it), since their faces could then leave the 10% band down to the chart guard's floor.  The A/B (lqa5,
 * VESUVIUS_LAYER_FIX_BARRIER_AUDIT=0): the three charts fixed by the local step, the five leaves at 96-100%.  "1" in the
 * environment turns it on. */
#define ASM_LAYER_FIX_BARRIER_AUDIT 0
/* (2026-11-16, lqa5, vesuvius-c-16) FIX_RELAX (1): after each qualification solve, the feasible local step (ala_fix_relax):
 * the vertices of each face outside the 25% band and of the faces around them move one at a time by a compass search on
 * the solve's own weighted energy, a move accepted only when it lowers that energy and keeps every guard of
 * ala_source_preserved on the faces it changes.  lqa4 on PHerc1545 10^3 still left 5 strict faces: the global solves of
 * their groups took steps of length 0 ("97 trial steps refused by source metric bounds"), their guards active at the start.
 * At most FIX_RELAX_SWEEPS sweeps, each repeated only while a vertex moved.  VESUVIUS_LAYER_FIX_RELAX=0 turns it off. */
#define ASM_LAYER_FIX_RELAX 1
#define ASM_LAYER_FIX_RELAX_SWEEPS 20
/* (2026-11-16, lqa6, vesuvius-c-16) Two findings of lqa5 on PHerc1545 10^3 (the local step fixed lqa4's three stuck charts):
 *   FIX_GROSS_STAYS (1): a chart measured gross in any qualification round stays on the gross track (cut from
 *     FIX_METRIC_ROUND while it fails).  Chart 21195, a certified leaf the glue crushed to sigma 0.33-2.65, was re-solved
 *     to 98.4% inside the 25% band -- past the gross line, not into the band -- and kept glued as a sliver: 38 faces refused
 *     where lqa4 had cut it (it then takes its certified leaf layout back, inside the band).
 *   FIX_RELAX_BAND10 (1): the local step also moves the faces outside the 10% band of a chart under 95% of its area
 *     inside it (the audit's other refusal; five certified leaves ended at 81-95%). */
#define ASM_LAYER_FIX_GROSS_STAYS 1
#define ASM_LAYER_FIX_RELAX_BAND10 1
/* (2026-11-16, lqa7, vesuvius-c-16) FIX_CHILD_SOLVE (1): every contact child (a trim's shed faces, its own piece with no
 * relation, at the glued layout) is solved alone after it is built, like a lone chart, with the qualification's weights and
 * local step.  lqa6 on PHerc1545 10^3: 0 strict faces and 0 overlaps; the audit's last three refused charts were contact
 * children at 79-94% of their area inside the 10% band, a layout no solve visited again.  VESUVIUS_LAYER_FIX_CHILD_SOLVE=0
 * turns it off for an A/B. */
#define ASM_LAYER_FIX_CHILD_SOLVE 1
/* (2026-11-16, lqa8, vesuvius-c-16) FIX_CHILD_RETRY (1): a contact child still outside the certificate after its solve is
 * solved once more from that layout with the audit's 25% barrier (a lone piece has no neighbour to drag); the second layout
 * is kept only when it passes.  lqa7 on PHerc1545 10^3 left one child of 262 faces at 94.56% inside the 10% band (from
 * 78.7%).  Also (lqa8): a qualification solo solve (fix) gets FIX_ITERS and POLISH_TOLERANCE, not SOLO_ITERS (40) and
 * SOLO_TOLERANCE (1e-4). */
#define ASM_LAYER_FIX_CHILD_RETRY 1
/* (2026-11-16, lqa9, vesuvius-c-16) FOLLOW_MEASURE (1): for every group the follow-up solves, its measurement -- the
 * overlapping pairs and the charts' metric shares -- replaces the glue rounds' in the lists the qualification starts from,
 * as the qualification's own rounds already do.  Since lqa2 turned the follow-up on, the qualification acted on the glue
 * rounds' measurement: on PHerc0358 42^3 slab a (lqa8) every overlapping pair the audit refused (23 in pass 1, 27 in pass
 * 2) had been measured only by the follow-up, and pass 1 trimmed and separated pairs from 196 glue measurements the
 * follow-up had already parted (lqa2 and lqa8 both ended with the same 154 overlapping triangle pairs).
 * VESUVIUS_LAYER_FOLLOW_MEASURE=0 turns it off for an A/B. */
#define ASM_LAYER_FOLLOW_MEASURE 1
/* (2026-11-16, lqa9) FIX_PROGRESS (1): with the closing round (FIX_SEPARATE and re-solves), the solve rounds go on past
 * FIX_ROUNDS while the culprits of the latest measurement inside glued pieces (overlapping pairs and charts outside the
 * certificate) keep falling, FIX_ROUNDS_MAX rounds at most in all; the first round past FIX_ROUNDS that measures no fall
 * is the closing round.  A round count is a work limit, not a convergence condition (CLAUDE.md, 2026-10-27): slab a on
 * lqa8 went 4,264 -> 1,302 -> 206 failing in its three solve rounds, and the closing round left 32 charts outside the band
 * (pass 2: 4,080 -> 1,317 -> 179, 48 left).  VESUVIUS_LAYER_FIX_PROGRESS=0 turns it off for an A/B. */
#define ASM_LAYER_FIX_PROGRESS 1
#define ASM_LAYER_FIX_ROUNDS_MAX 12
/* (2026-11-16, lqa10, vesuvius-c-16) FIX_REFINE (1): a piece of one chart (a lone chart, a contact child) still outside the
 * chart certificate after its solve is solved again WITHOUT the source-metric guard and barrier, with the qualification's
 * face weights recomputed and doubled each round on the faces still weighed (REFINE_ROUNDS rounds at most, a face's
 * weight at most REFINE_WEIGHT_CAP); still outside, its faces are refined exactly 1 -> 4 at their edge midpoints
 * (asm_refine.h; the 3-D surface does not move, and the audit proves it by regenerating the refinement) and solved the
 * same way, 1..REFINE_LEVELS levels.  The first layout the certificate takes, with no self-overlap, stays; none: the chart
 * and its layout as they were.  The user, 2026-11-16, on slab a's five lone charts: "the original geometry doesn't have
 * enough DOF for SLIM to be happy" and "Do exact for now".  Measured (analysis, tiny_charts/ in the ladder folder): a
 * band-weighted SLIM brought a 50-degree cone, a ring and a hole hiding 22 degrees inside both of the audit's bands only
 * at 16-64 times the faces (77.8-89.7% -> 96.4-98.7% of the area inside the 10% band); 168929 needed no refinement, only
 * no guard.  VESUVIUS_LAYER_FIX_REFINE=0 turns it off for an A/B. */
#define ASM_LAYER_FIX_REFINE 1
#define ASM_LAYER_REFINE_LEVELS 3
#define ASM_LAYER_REFINE_ROUNDS 12
#define ASM_LAYER_REFINE_ITERS 1000         /* each solve to convergence (the energy drop under REFINE_TOLERANCE of the excess) */
#define ASM_LAYER_REFINE_TOLERANCE 1e-9
#define ASM_LAYER_REFINE_WEIGHT_CAP 1e4
/* (2026-11-21, lqa27, Claude; the user: "Prototype faster SLIM") the free solves (ala_free_solve: FIX_REFINE and
 * FIX_FREE_PIECES) were measured on PHerc0211 32^3's first pass (11-19..21, 35.1 h, killed in its last free piece round):
 * 2,331 of 3,161 logged SLIM solves (218 of 230 solver-hours) ran to their budget, because REFINE_TOLERANCE (1e-9 of the
 * excess) is never met inside it -- and they were NOT converged: at the cap the median clean solve still predicted 1e-3 of
 * the excess for a full step (p90 4.2e-3; the flip-limited ones p90 0.19).  The budget ended a slow crawl.
 * FREE_ANDERSON: Anderson acceleration (type II, Walker & Ni 2011; Peng et al. 2018 for local-global solvers) of the
 *   SLIM map u -> x(u) (the proxy's global solve) over the last FREE_ANDERSON iterates: the extrapolated point is a
 *   search direction from u under the same flip bound, and it stands only when its energy is below the plain SLIM step's
 *   (else the plain step stands; FREE_ANDERSON_RESET rejections in a row clear the history).  0 = off (lqa26).
 * FREE_PLATEAU_TOL: a free solve is converged once the proxy's predicted full-step decrease falls under this fraction of
 *   the energy above the isometric floor on FREE_PLATEAU_RUN iterations in a row (a Newton-decrement test on the same
 *   proxy the step solves; independent of how short the line search cut the step).  0 = off (lqa26: the budget).
 * VES_ASSEMBLY_FREE_ANDERSON=<m> and VES_ASSEMBLY_FREE_PLATEAU_TOL=<fraction> switch them for an A/B (0 = off). */
#define ASM_LAYER_FREE_ANDERSON 5
#define ASM_LAYER_FREE_ANDERSON_RESET 3
#define ASM_LAYER_FREE_ANDERSON_REG 1e-10     /* Tikhonov term on the history's Gram matrix, relative to its trace */
#define ASM_LAYER_FREE_PLATEAU_TOL 1e-6
#define ASM_LAYER_FREE_PLATEAU_RUN 2
/* (2026-11-16, lqa10) FIX_FREE_PIECES (1): a glued piece the qualification left with a chart outside the certificate is
 * solved once more as a whole, unguarded with the same band weights (FIX_ITERS a solve; a run of solves stops when the faces
 * outside the margin band stop falling); kept only when the whole piece passes the certificate with every joined seam
 * passing and no contact.  VESUVIUS_LAYER_FIX_FREE_PIECES=0 turns it off for an A/B. */
#define ASM_LAYER_FIX_FREE_PIECES 1
/* (2026-11-16, lqa11) FIX_GLUED_REFINE (1): a piece the free solve puts back has its charts outside the certificate refined
 * exactly in place (their witness trims and gaps rebuilt by AsmContinuity_retrim) and is solved free again, 1..REFINE_LEVELS
 * levels; kept on the free pieces' rule, else every chart, witness side and layout of the piece goes back.  The user,
 * 2026-11-16: "the original geometry doesn't have enough DOF for SLIM to be happy"; "Do exact for now"; and on engines:
 * "I want stable engines we can run that work".  VESUVIUS_LAYER_FIX_GLUED_REFINE=0 turns it off for an A/B. */
#define ASM_LAYER_FIX_GLUED_REFINE 1
/* (2026-11-17, lqa12) FIX_RESEED (1): before any refinement, a piece the free solve puts back has its charts outside the
 * certificate given their CERTIFIED LEAF layout back, each fitted rigidly (a proper rotation and a translation, the glue's
 * Procrustes) to the rest of the piece along the active seams, and is solved free again; the refinement levels are then
 * seeded from the certified leaf too.  vesuvius-c-fd, slab a lqa10: the six glued charts that stay outside alone from the
 * glued layout (refined x4..x64 too) all come inside both bands from a fresh injective start at their own density -- a
 * trapped start (locally injective, globally twisted), which refinement only interpolates.  A re-seed whose fit leaves a
 * flipped face, or a chart with no seam to a fitted chart, is refused before the solve.  VESUVIUS_LAYER_FIX_RESEED=0
 * turns it off for an A/B. */
#define ASM_LAYER_FIX_RESEED 1
/* (2026-11-17, lqa13) FIX_FREE_SEPARATE (1): a free piece solve whose every chart came inside and every joined seam passes,
 * refused only for contact pairs the solve made, has those pairs separated by the qualification's minimum cut (the user's
 * 11-16 amendment: kept overlap -> cannot-link -> minimum cut, "not too many"); kept when every pair ends in two pieces.
 * PHerc0358 42^3 slab a, lqa12 pass 1: two re-seeded pieces had every chart inside and only 1-2 new contact pairs, at every
 * level.  VESUVIUS_LAYER_FIX_FREE_SEPARATE=0 turns it off for an A/B. */
#define ASM_LAYER_FIX_FREE_SEPARATE 1
/* (2026-11-17, lqa13) FIX_LAST_CUT (1): the absolute last resort.  The user, 2026-11-17, on the pieces whose seams force
 * the distortion: "I guess we should allow a cut as an *absolute* last resort".  A piece still out after every attempt
 * (as glued, re-seeded, x4..x64) is re-seeded once more and, still out, loses the ONE joined seam its leaves fit worst after
 * the rigid fit (a recorded tear), then is solved again: one cut per piece a round, at most LAST_CUT_ROUNDS rounds, so at
 * most LAST_CUT_ROUNDS-1 cuts (the last round only re-solves).  A piece still out at the end gets every seam it cut joined
 * again: a cut that brings nothing inside is no tear to keep.  VESUVIUS_LAYER_FIX_LAST_CUT=0 turns it off for an A/B.
 * (lqa14) 16 rounds, not 4: the user set no count ("cut the fewest seams ... one at a time"), and the cutting ends by
 * itself once each chart outside stands free on its certified leaf, which is inside by construction; the rounds only bound
 * the run time.  Slab a's lqa12 run left pieces with two charts outside (211300/211314, 525059/525060), for which three
 * cuts can be too few. */
#define ASM_LAYER_FIX_LAST_CUT 1
#define ASM_LAYER_LAST_CUT_ROUNDS 24
/* (2026-11-17, lqa15) FIX_TARGETED_REFINE (1): a glued refinement attempt (x4, x16, x64) raises only the charts still outside
 * the certificate at the piece's last attempt; a candidate that came inside keeps the level it came inside at (0: re-seeded
 * at its own density), and a piece none of whose charts goes up is not solved again (it would repeat its last attempt).
 * Every chart still outside is still tried at x4, x16 and x64 before the last resort.  lqa11..14 refined every candidate
 * at every level: PHerc0358 42^3 slab a's 258-chart piece ran 730,343 faces at x64 (946 s a solve, up to 12 solves) for
 * two charts still outside; lqa10's pass 2 had 14 stuck charts in one 640-chart piece.  The last resort (lqa15) also cuts
 * one seam per chart still outside a round (a seam two of them share once), not one per piece.
 * VESUVIUS_LAYER_FIX_TARGETED_REFINE=0 refines every candidate at every level for an A/B. */
#define ASM_LAYER_FIX_TARGETED_REFINE 1
/* (2026-11-17, lqa16) FIX_LAST_CUT_REJOIN (1), proposed by vesuvius-c-fd: lqa15's last resort cuts one seam per chart outside
 * a round, which can cut a seam that a single cut and a re-solve would have spared -- the plan the user approved cuts "the one
 * seam ... then re-solve; repeat only while the chart is still out".  A piece kept after several last-resort cuts has each but
 * its worst-fitting cut joined again, the best-fitting first, solved from its kept layout; the re-join stays when the piece
 * passes as it stands (every chart inside, every seam passing, no contact), else the seam is cut again and the kept layout put
 * back.  VESUVIUS_LAYER_FIX_LAST_CUT_REJOIN=0 turns it off for an A/B. */
#define ASM_LAYER_FIX_LAST_CUT_REJOIN 1
/* (2026-11-17, lqa17) FIX_LONE_RECHECK (1): a certified leaf that ends alone takes its leaf layout back, but its certificate
 * is its chart's as the hierarchy cut it; the layer assembly's overlap trims can take faces away since.  PHerc0358 42^3 slab
 * a, lqa16 pass 1: chart 592012 certified at 4,093 vox^2, placed with 3,114 vox^2 left at 94.82% inside the 10% band (the
 * audit's chart certificate wants 95%), never measured by the engine -- one of the two charts the pass's audit refused;
 * lqa10's pass 2 had a third (52343, 94.5%).  Every lone certified leaf is measured as it now stands; one outside is solved
 * alone like an uncertified one, then refined.  VESUVIUS_LAYER_FIX_LONE_RECHECK=0 turns it off for an A/B. */
#define ASM_LAYER_FIX_LONE_RECHECK 1
/* (2026-11-17, lqa17) FIX_CONE_SLIT (1) -- the user, 2026-10-29: "Only a tear required to correct a cone singularity is
 * allowed; optimize its placement."  A lone chart outside the chart certificate after every attempt (its solve alone,
 * unguarded, refined x4..x64) whose interior holds a cone singularity is slit from its strongest cone to the boundary along
 * the shortest 3-D edge path and solved alone again on its own faces (no refinement: the audit regenerates refinements from
 * the source faces, which know no slit); the slit stays only when the chart then passes, else the chart is put back.  At
 * most CONE_SLITS cones a chart, one at a time.  A cone is an interior vertex whose 3-D angle sum differs from 2 pi by more
 * than CONE_SLIT_RAD radians -- the flatten module's convention (AsmFlatten_crumple_faces' cone_rad 0.3 in asm_flatten.c).
 * The slit keeps every face and source vertex id (the audit's source ledger sees the same faces); it is recorded in
 * layer_cone_slits.csv and the JSON (cone_slits, cone_slit_length), not in the relation ledger.  Slab a: chart 336204 (16
 * faces, a +53.1 deg cone, 62% inside the 10% band at every refinement), the other chart its pass 1 audit refused.
 * VESUVIUS_LAYER_FIX_CONE_SLIT=0 turns it off for an A/B. */
#define ASM_LAYER_FIX_CONE_SLIT 1
/* (2026-11-18, lqa18) The user, with slab a's pass 1 on lqa17 still running: "Make sure this thing actually passes."  The
 * second pass has larger free pieces (lqa16's, stopped: 23 pieces, one of 573 charts with 18 outside; the solve opened a
 * joined seam in 7 of the 14 put back as glued), and lqa13..17's ladder had ways to end with a piece put back:
 * - FIX_KEEP_REVERTED (1): a job whose solve opens a joined seam is reverted to the layout before it.  For a re-seeded piece
 *   that is the certified leaves fitted rigidly: no chart outside, so no later attempt ran and the last resort stopped
 *   ("every chart inside").  The layout a job ends on is now judged as it stands: kept when every chart is inside, every
 *   joined seam passes and there is no contact.  VESUVIUS_LAYER_FIX_KEEP_REVERTED=0 refuses every reverted job for an A/B.
 * - The last resort's plan (ala_last_cut_plan; lqa19: ONE seam at a time for each chart it fails on, re-solved between, as
 *   the user approved -- vesuvius-c-fd's review of lqa18, which freed a chart after two seams): a chart outside that stands
 *   alone no longer holds its piece back (the lone stage restores, measures, solves and slits it); a chart folded on itself
 *   counts as outside; a chart with no certified leaf loses the seam the solved layout fits worst; with every joined chart
 *   inside, the one joined seam that fails the witness test worst is cut; a piece with nothing to re-seed still runs its
 *   rounds.  A chart is freed outright (every joined relation) only from round LAST_CUT_FREE_ALL_ROUND on -- the run-time
 *   bound of LAST_CUT_ROUNDS (24) rounds -- counted apart (last_cut_freed_seams) and put to the user before the run is used.
 * - LAST_CUT_REJOIN_TRIALS: at most this many re-join trials a piece (the best-fitting cuts first): each is a solve of the
 *   whole piece (a 573-chart piece: 10-25 minutes), and lqa16's pass 1 re-joined none of 3. */
#define ASM_LAYER_FIX_KEEP_REVERTED 1
#define ASM_LAYER_LAST_CUT_FREE_ALL_ROUND 21
#define ASM_LAYER_LAST_CUT_REJOIN_TRIALS 4
#define ASM_LAYER_CONE_SLIT_RAD 0.3
#define ASM_LAYER_CONE_SLITS 4
/* (2026-11-18, lqa20) Slab a's second pass on lqa19 (the rehearsal, job 61648, and the real attempt 14 alike): the free
 * piece pass ended with no piece put back, and the region pack then refused the WHOLE layout for one chart -- contact child
 * 687693, 38 faces, 344.7 vox^2, 106.3 vox^2 of it with a valid map -- so no audit ran after 6.7 hours.
 * - A contact child takes its faces' layout from its parent when the children are built, after every solve.  A trim leaves
 *   the shed faces' vertices in the parent, used by no face of it; a later solve of the parent moves only the vertices its
 *   remaining faces use, so a shed face can straddle moved and unmoved vertices and come out flipped.  SLIM cannot start
 *   from a flipped face (the child "kept its layout (solve failed)"), neither can the refinement, and the pack certifies
 *   every placed face (AsmMetric_preserved refuses any face without a valid map).
 * - FIX_CHILD_SEED (1): a child whose inherited layout holds a face with no valid map is seeded from its parent's leaf
 *   layout (flip-free by the leaf's own check, certified or not), else from its own source map; its solve alone follows as
 *   for every child.  VESUVIUS_LAYER_FIX_CHILD_SEED=0 turns it off for an A/B.
 * - FIX_CHILD_SLIT (1): the cone slit (FIX_CONE_SLIT, the user's "Slit it") also serves a contact child still outside the
 *   certificate after its solve, retry and refinements: a piece of one chart like a lone chart.  Recorded with its kind in
 *   layer_cone_slits.csv.  VESUVIUS_LAYER_FIX_CHILD_SLIT=0 keeps the slit to lone charts.
 * - FIX_PACK_VALID (1): before the obligations and the tables every placed chart is measured as the pack will measure it;
 *   one with a face that has no valid map is left out of the layout (unplaced: the audit counts its faces as unplaced
 *   source, never absent), its joins cut and recorded as tears.  The pack itself leaves out a one-chart piece it refuses
 *   and packs the rest again, at most PACK_DROPS times.  One chart can no longer end a run without an audit.  Each is
 *   listed in layer_unplaced_charts.csv and counted (charts_unplaced); a run with any goes to the user before it is used.
 *   VESUVIUS_LAYER_FIX_PACK_VALID=0 restores the refusal of the whole layout for an A/B.
 * - (lqa21) A contact child never carries its parent's refinement level: it holds the parent's source faces on original
 *   vertices.  The free piece pass refines glued charts before the children are built; a child of one inherited the level,
 *   could then not be refined itself, and the audit's refinement proof would refuse its faces as foreign (the whole slab's
 *   source ledger).  Unconditional. */
#define ASM_LAYER_FIX_CHILD_SEED 1
#define ASM_LAYER_FIX_CHILD_SLIT 1
#define ASM_LAYER_FIX_PACK_VALID 1
/* - FIX_UNPLACE_OUTSIDE (1): a piece of ONE chart -- a lone chart or a contact child -- still outside the chart certificate
 *   after its solve alone, the unguarded solve, the refinements x4..x64 and the cone slit is left out of the layout
 *   (unplaced) instead of standing in it as an accepted chart the audit must refuse the whole slab for.  It keeps its
 *   faces in the run (the audit's unplaced source: retained unresolved work), is listed in layer_unplaced_charts.csv
 *   (stage outside_certificate) and counted (charts_unplaced, outside_unplaced); a run with any goes to the user before
 *   it is used.  A chart of a larger piece is never left out this way.  VESUVIUS_LAYER_FIX_UNPLACE_OUTSIDE=0: off. */
#define ASM_LAYER_FIX_UNPLACE_OUTSIDE 1
#define ASM_LAYER_PACK_DROPS 8
/* (2026-11-18, lqa22) Accounting only: the geometry and the stored run are lqa21's.
 * - The audit (asm_audit.c) records the open seam of a contact-split pair that no relation requires as a tear of kind
 *   contact_split_open (stage7_tears.csv; torn_seams, torn_seam_length; torn_contact_split_open and its length).  The
 *   relation keeps its flags: the grow-join reads ASM_REL_TORN relations as join records, so flagging them would change
 *   its input.  Slab a: 1,827 such seams (44,029 vox) beside 9,126 recorded tears.
 * - The layer assembly writes the split ledger (layer_split_children.csv, "split_ledger" in layer_assembly.json): every
 *   contact-split child and every trim child, its status and the 3-D length of its cut.  Trim children have no relation
 *   at all, so their cuts were in no ledger in either pass.
 * - sheet_assemble --layer-split-ledger-case proposal.asr dir trim_children writes the same ledger for a stored result,
 *   and --audit-checkpoint proposal.asr dir re-audits one under the new rule: results made on lqa21 need no re-run.
 * (2026-11-18, lqa23; the user: "yeah, count them on their own line") Accounting only, the geometry is lqa22's:
 * - a contact-split child with no relation to its chart that the field holds or tears (none, or one a gate rejected), in
 *   another component than its chart, is recorded as a tear of kind contact_split_unrelated, its length the 3-D cut
 *   (AsmContactSplit_cut); the torn pair relations get their own line (contact_split_torn);
 * - trim children carry ASM_CHART_TRIM_CHILD and the audit counts them on their own line (stage7_trims.csv,
 *   trim_children / trim_cut_length), never as tears.  A result made before lqa23 has no such flag: give its trim count
 *   to --audit-checkpoint (layer_assembly.json trim_children.children).
 * (2026-11-19, lqa24; the user chose "Nested-dissection ordering") Speed only: the SPD systems of SPARSE_ORDER_ND_MIN
 * (100,000) unknowns and more are ordered by METIS's nested dissection instead of AMD (src/flatten/sparse_solve.c,
 * SPARSE_ORDER_ND; METIS 5.2.1 + GKlib vendored unmodified, cmake/VesMetis.cmake).  PHerc0211's layer assembly spent 91%
 * of its slowest group solves refactoring ~2.3M-unknown SLIM systems under AMD.  Measured on SPICYBOY, one thread, the
 * 2 x 2-block grid systems of --sparse-order-benchmark: refactor 1.07x faster at 80k unknowns, 1.53x at 0.5M, 1.74x at
 * 1.28M, 1.88x at 2.3M (70.7 s -> 37.7 s); the solutions agree to ~3e-15.  A different ordering rounds differently, so
 * results match lqa23's to rounding, not bit for bit; smaller systems are unchanged.  VESUVIUS_SPARSE_ORDER_ND=0 = AMD.
 * (2026-11-19, lqa25) The grids overstated it.  Real systems, AMD against ND (rounds 0-1 on SPICYBOY): the refactorizations
 * gain 1.02-1.17x on slab a's ribbons and 1.05-2.3x on PHerc0211's denser systems, and lqa24's one lock around METIS cost
 * more than that (round 0: slab a +4.7%, 0211 -4.9%).  lqa25: no lock (GKlib's generator per thread,
 * src/flatten/metis_random_tls.c), threshold 200,000 unknowns. */
/* a diagnostic dump (layer_chart_<id>_<tag>.txt) is written for charts of at most this many faces */
#define ASM_LAYER_CHART_DUMP_FACES 20000
/* (2026-10-29, the user: "If this is just about mesh element quality and we are tearing perfectly good pieces for no good
 * reason, we should *obviously* not do that") Measured on PHerc0306B 32^3: the qualification cut whole charts for overlaps
 * of median 73 vox^2 = 2.5% of the smaller chart (p90 11.7%), two thirds of them between related charts -- the
 * rectangular holes.  OVERLAP_TRIM (1): an overlap under TRIM_MAX_FRACTION of the smaller chart removes only the
 * overlapping faces of the chosen chart (ala_trim_overlap; faces holding a joined seam's witness stay), which stays glued;
 * TRIM_KEEP: a trim leaving its largest part under this share of the chart cuts the whole chart as before. */
#define ASM_LAYER_FIX_OVERLAP_TRIM 1
#define ASM_LAYER_FIX_TRIM_MAX_FRACTION 0.25
#define ASM_LAYER_FIX_TRIM_KEEP 0.75
/* (2026-10-29) the glue rounds no longer evict a small chart for an overlap: the overlap stays in the qualification's
 * list and is trimmed face by face (or the chart cut whole when gross).  A small chart under 99% inside the band is
 * still evicted. */
#define ASM_LAYER_EVICT_OVERLAP_TRIM 1
/* (2026-10-29, the user on the trimmed faces: "Split them off") TRIM_SHED (1): the faces a trim takes are not deleted --
 * every chart's trims become ONE contact child (asm_contact_split.h) holding them at their glued layout, its own piece,
 * so no source face leaves the assembly (the audit's source preservation; the take-in never waives it). */
#define ASM_LAYER_FIX_TRIM_SHED 1
/* (2026-10-29, pe12) A trim must leave every JOINED seam of its chart measurable as the audit measures it: pe10's
 * 10,533 trimmed charts left 7,596 joined seams unmeasurable (a witness without both trims, or boundary runs that no
 * longer weigh the witnesses), unresolved repair seams the take-in never waives.  The faces on every joined-seam
 * witness and on every boundary path between consecutive witnesses (within ASM_CONT_RUN_MAX_STEP of arc: the runs the
 * audit weighs along) are never trimmed, and a protected face never leaves with a smaller part (the trim is refused).
 * (pe12's two face rings around the witnesses kept 9x pe10's overlaps on a crop.)  VERIFY (1) re-checks each trimmed
 * chart's joined seams (AsmBoundary_weights) after its correspondences are rebuilt; a chart that fails gets its faces
 * back and is cut whole as before. */
#define ASM_LAYER_FIX_TRIM_VERIFY 1
/* (2026-10-29, pe13; the user's complaints: rectangular holes, unattached seams) SEAM_KEEP (1): an overlap whose trim
 * is refused or rolled back FOR A SEAM (a protected face would leave with a smaller part; the re-check found a joined
 * seam unmeasurable) stays as it is -- the chart whole, its seams joined, the overlap counted by the audit -- instead
 * of cutting the whole chart out (a rectangular hole and its seams torn; pe12c's audited crop: 131 such cuts).  A trim
 * refused because too much of the chart would go (stacked material) still cuts it whole. */
#define ASM_LAYER_FIX_TRIM_SEAM_KEEP 1
/* (2026-10-29) MINCUT (1): before the glue rounds' regrouping, each overlap cannot-link separates its two charts by a
 * minimum s-t cut (common/maxflow.h) over the contested charts' surviving joins.  A join costs the grouping's own
 * evidence score, witnesses / (1 + rms), times its class's trust W_* (ala_class: an original cut, relate's join, SHORT,
 * WEAK, a layer-cut rejoin, a cross-wrap rejoin), in SCALE integer units.  The greedy regrouping left alone every chart
 * whose own joins came after the pair's sides had met (PHerc0306B 32^3 line81: a 12-witness cross-wrap join stayed,
 * the charts around the overlap ended alone). */
#define ASM_LAYER_MINCUT 1
#define ASM_LAYER_MINCUT_W_CUT 2.0
#define ASM_LAYER_MINCUT_W_JOIN 1.0
#define ASM_LAYER_MINCUT_W_SHORT 0.5
#define ASM_LAYER_MINCUT_W_WEAK 0.25
#define ASM_LAYER_MINCUT_W_LAYER_CUT 0.1
#define ASM_LAYER_MINCUT_W_CROSSWRAP 0.05
#define ASM_LAYER_MINCUT_SCALE 1024.0
/* (2026-10-29, pe11) MINCUT_JOINT (1): a group's overlap pairs are first cut TOGETHER -- 2-coloured into the two layers
 * that land on each other, one cut between the colours -- then pair by pair what is still joined.  The pairwise cut
 * alone cut PHerc0306B 32^3 line81's box rows off one by one (each hangs on one or two joins) instead of the fused
 * connection between the wraps.  OFF (0) since pe16: the full 0306B 32^3 A/B (local, same inventory) measured joint vs
 * pairwise size-weighted mean piece 3.84M vs 4.59M vox^2, tears 35,016 vs 32,097, original >= 1M pieces split 13 (33M)
 * vs 3 (7M); line81's box joined 11 vs 10 of its 16 seams -- the hop-distance orientation cuts in the wrong place. */
#define ASM_LAYER_MINCUT_JOINT 0
/* (2026-10-29, pe18) WINDING_CUT (1): before each round's solves, a group whose joins close a cycle winding once around
 * the scroll axis (a ring: no flattening without a cut or a fold) loses the cheapest set of joins that leaves no such
 * cycle -- a minimum cut in its cyclic cover (ala_cut_windings), priced like the overlap cuts.  PHerc0306B 32^3
 * line81's 2,938-chart round-0 group (376 degrees around the axis) opened by cutting two weak joins (1.0 witness
 * units).  Needs the run's --axis (or VESUVIUS_LAYER_AXIS); experiment-only VESUVIUS_LAYER_WINDING_CUT=0 = off. */
#define ASM_LAYER_WINDING_CUT 1
/* (2026-10-30, pe22: the user approved pe20z -- "promote pe20z to approved") CHILD_REJOIN (1): a contact child may rejoin
 * the chart it was split from, at the cross-wrap veto's class 5, unless relate marked the seam a contact, a cross-wrap, a
 * layer cut, dropped or switched; the pe20y guard cuts a rejoin a fused wall depends on.  FUSED_CUT (1): every fused wall
 * the winding certificate finds in a live group is a cannot-link for the overlap cut's minimum cut.  PHerc0306B 32^3 worker
 * first pass, pe18 -> pe20z: fused walls (wrap mergers) 1,444 -> 0, tears 30,309 -> 18,967, slits in a piece 2,404 -> 67,
 * largest piece 28.25M -> 30.35M vox^2, overlapping pairs 18,104 -> 13,801.  VESUVIUS_LAYER_CHILD_REJOIN=0 /
 * VESUVIUS_LAYER_FUSED_CUT=0 turn them off (=1 on). */
#define ASM_LAYER_CHILD_REJOIN 1
#define ASM_LAYER_FUSED_CUT 1
/* (2026-10-31, pe23; EXPERIMENT, off -- the user: "we'll fix the final fused-wall cut (for these two only!)") FINAL_FUSED_CUT
 * (0): after the qualification every piece is judged once more by the winding certificate and each fused wall is separated
 * by the same minimum cut (ala_final_fused_cut).  The rounds judge only the groups in play; PHerc0211 32^3's first pass
 * (pe20z) still held one fused wall (charts 506414 / 506869 through chart 57735), PHerc0800's one (158350 / 158382).
 * VESUVIUS_LAYER_FINAL_FUSED_CUT=1 turns it on; the default stays off until a measured A/B. */
#define ASM_LAYER_FINAL_FUSED_CUT 0
/* (2026-11-01, vesuvius-c-28; EXPERIMENT, off -- the user's goal: "achieve parity on pherc1203 with the Big Sheet") EJECT
 * (0): the first grouping's and the rounds' stacked-layer certificate judged as the bottom-up's merge phase judges it
 * (asm_repair_hierarchy v3/v4, ASM_WINDING_EJECT / ASM_WINDING_EJECT_DUPLICATES: the 10-09 asm_v4rejoin that built the
 * Big Sheet, ONE 64.8M vox^2 region over PHerc1203's innermost turns).  A fused wall pair or a duplicated surface between
 * the two sides is a conflict: a greedy weighted cover ejects the cheaper charts and the rest of the union goes ahead; the
 * union is refused only when the cover's lower bound exceeds ASM_LAYER_EJECT_FRACTION x the smaller side (the merge phase
 * of ahb_layer_loss_impossible).  Wrap-crossing cycles, unreached and untested pairs no longer refuse (the hierarchy leaves
 * them to the seam, contact and winding checks after it).  An ejected chart joins nothing for the rest of the run (a lone
 * chart); a grouping that ejected re-runs, up to ASM_LAYER_EJECT_PASSES.  The overlap cannot-links stay absolute.  pe23b's
 * PHerc1203 core: 1,266 stacked refusals between the core's pieces and a ~9M vox^2 (one turn) cap against the Big Sheet's
 * 64.8M.  VESUVIUS_LAYER_EJECT=1 turns it on; the default stays off until a measured A/B. */
#define ASM_LAYER_EJECT 0
#define ASM_LAYER_EJECT_FRACTION 1.0
#define ASM_LAYER_EJECT_PASSES 4
#define ASM_LAYER_SOLO_ITERS 40
#define ASM_LAYER_SOLO_TOLERANCE 1e-4
/* The selection written beside the full assembly (<out>/selection): the largest this many pieces (the user,
 * 2026-10-20: "a small (<20) ... selection of components"). */
#define ASM_LAYER_SELECT_PIECES 19
/* Holes inside assembled pieces (asm_repair_layer_fill.inc, 2026-10-20; the user: "We should also do things about
 * the holes inside the charts"): each piece is rasterized on a GRID_VOX UV grid carrying each node's 3-D surface
 * point; an enclosed uncovered region up to MAX_AREA vox^2 is closed by the harmonic
 * continuation of its rim's 3-D points (SOR: OMEGA, at most SOR_SWEEPS sweeps, stopping below SOR_TOLERANCE vox of
 * change) and meshed as FILL faces beside -- never inside -- the audited export.  MAX_NODES bounds one piece's grid
 * by index representation only (the fill mesh's int32 vertex ids; the 2026-09-22 resource rule): 2^24 until
 * 2026-10-21, which left the four largest pieces of the PHerc0358 21^3 selection (17-25 M nodes, 29 B a node)
 * unfilled.  The winding ribbon export fills its laid-out pieces too (2026-10-21). */
#define ASM_FILL_GRID_VOX 1.0
/* ---- the SOLID pass (v8, asm_grow_join.inc agj_solid_group) and the fill's CT gate -----------------------------------
 * The user, 2026-10-22: "after we get the solid piece we need to clean up basically all the holes, and then completely
 * reparameterize post-join. the goal should be to try to minimize distortion throughout"; "Why can't we close that hole
 * regardless?" (a void reached through a fistula wider than the v7 closing of 6 vox, past the 32768 vox^2 cap). */
#define ASM_SOLID_PASS 1                 /* after each round's joins: every group one solid, re-flattened whole */
#define ASM_SOLID_CLOSE_VOX 48.0         /* the closing that seals trails, bays and fistula mouths narrower than 96 vox */
#define ASM_SOLID_TARGET_NODES 400000.0  /* the solid's grid: ASM_GJ_PROXY_VOX, coarser past this many nodes */
#define ASM_SOLID_CT_REACH_VOX 3.0       /* the CT gate's peak: the brightest within this of a node along its normal */
#define ASM_SOLID_CT_FRAC 0.75           /* a membrane's median peak under this x the piece's own: no papyrus, open */
#define ASM_SOLID_CT_SAMPLES 4096        /* nodes sampled for a median */
#define ASM_SOLID_SLIM_ITERS 24
#define ASM_SOLID_SOR_SWEEPS 1500        /* the solid's membranes (a coarse grid; the fill's own solve is ASM_FILL_SOR_SWEEPS) */
#define ASM_SOLID_MAX_MOVE_VOX 160.0     /* a re-flattening that moves a node past this (its rigid part out) is refused */
#define ASM_SOLID_FILL_SIGMA 2.0         /* v8h: a spanned membrane's face is the fill when its new layout is within this of an
                                          isometry (both singular values in [1/2, 2]); else it stays open for the next flatten */
#define ASM_DEDUP_VOX 2.0    /* v8l: a fill or growth face within this (3-D) of its group's papyrus shown elsewhere... */
#define ASM_DEDUP_UV 8.0     /* ... more than this away in the layout is a copy: the later one dropped */
#define ASM_SOLID_ALPHA_RADIUS_VOX 96.0   /* v8j: the scale-back eases from its crossing seeds to the full solve over this */
#define ASM_SOLID_ALPHA_STEPS 3          /* v8f: a solve that crosses itself is scaled back by halves, at most 3 times
                                          (to 1/8 of it) before the group is refused (v8d's pins sheared combs) */
/* v11 (2026-10-23, the user: "we no longer have fibers aligned with the X and Y axes of parameteric space everywhere, and
 * they will tend to bend and move all over the place ... critical for readability, inking, and ... a quadribbon"): the
 * SOLID pass's SLIM carries a FIBRE TERM -- each proxy face's area x lambda x c_f x sin^2(2 phi), phi the angle its SD2
 * fibre axis makes with the u axis in the layout, c_f the axis's presence-weighted 4-fold coherence over the face's four
 * samples (continuous: no gate) -- majorized in the local-global step by kappa |J - T_f|^2, T_f the rotation taking the
 * nearest arm of the cross to +u.  The group is first turned to the term's rigid optimum (within +-45 deg, so the piece's
 * prior fibre-frame turn survives) and KEEPS that turn: only the translation comes out of the solve (v8-v10 took the
 * whole rigid part out).  0 = off, byte-identical to v10b. */
#define ASM_SOLID_FIBRE_LAMBDA 0.5       /* 4x5x5 gj58/gj62/gj63 (0.1 / 0.5 / 2.0): 0.5 aligns the confident fibres best (faces
                                          * of coherence >= 0.75: 85% within 10 deg of an axis against 67% before; 2.0 refuses
                                          * more solves) for 5 points of area within 5% of an isometry */
#define ASM_SOLID_FIBRE_CACHE_SLOTS 32   /* the SOLID threads' fibre handles: chunk cache slots per volume (3 x 32 x 2 MB) */
/* v11 (2026-10-23, the user: "we should probably do a join round *first* then growth ... joining already-aligned meshes
 * seems like a good way to improve readability"): ROUND 0 joins the source pieces before anything grows -- its contact
 * records come from the source charts' boundary vertices (another piece's surface within the contact bound in the vertex's
 * tangent plane, as a growth front would find it), the joins and the SOLID pass follow, and round 1 grows the joined,
 * aligned groups.  0 = the rounds start with growth, as v6-v10. */
#define ASM_GROWJOIN_JOIN_FIRST 1
/* v11 (2026-10-23, the user: "given a cone singularity, [we prefer] to cut it out to the border so that things can flatten
 * correctly"): the SOLID pass cuts each CONE of the solid -- an interior node whose 3-D angle deficit, summed with a tent
 * kernel over ASM_SOLID_CONE_RADIUS_VOX, reaches ASM_SOLID_CONE_RAD and is the window's largest (a saddle, deficit negative,
 * is not cut: its lips would overlap) -- to the nearest rim or hole lip by the shortest 3-D grid path that never enters
 * source material, before the solve; the SLIM opens the slit, a chart vertex takes its side's displacement, and a fill or
 * growth face across the slit is dropped (the slit shows as a hairline).  A hole whose membrane's 3-D area is under
 * ASM_SOLID_SLIT_AREA_RATIO of its layout area is such a slit: left open, never spanned.  0 = no cuts (as v10). */
#define ASM_SOLID_CONE_CUTS 1
#define ASM_SOLID_CONE_RAD 0.7           /* radians of kernel-summed angle deficit: a cone (0.35 over 12 vox on the 4x5x5 gj61: 600-800
                                          * cones a round, 30-50 in a group -- the grown surface's corrugations, not crumples -- and
                                          * the biggest groups' solves refused for distortion; the selftest's cone of 0.9 rad
                                          * scores ~0.8 at its apex node) */
#define ASM_SOLID_CONE_NODE_RAD 0.1      /* a node's own deficit within a cone's window that gets a branch of the cut (the
                                          * discretization spreads a cone over its neighbouring nodes) */
#define ASM_SOLID_CONE_RADIUS_VOX 24.0   /* the kernel's reach (6 cells at the 4-vox proxy) */
#define ASM_SOLID_BLOCKER_SHEET_VOX 2.0  /* (v11f, the hole LEDGER only) a guard hit within this of the membrane's plane is the same
                                          * sheet (an unjoined piece sitting in the hole); farther, a touching layer */
#define ASM_SOLID_SLIT_AREA_RATIO 0.25
#define ASM_SOLID_CUT_CROSSING_FACES 2   /* proxy faces a cut's lips may cross per cut link (the overlap gate's budget) */
/* v11 (2026-10-23, the user: "we didn't actually grow the areas we wanted to grow on pherc0358 (notably the most recently
 * annotated close-up)"): the growth's ledgers -- piece_grow.json "per_piece" (each group's growth and refusals per round,
 * by its first source chart) and grow_rims.csv (every STRIDE-th empty node beside a piece's rim as the last growth round
 * left it, with the band's last refusal, its predicted 3-D point and its layout position; growth_analysis/growth_why.py
 * paints them on the region's bake).  0 = no rim ledger. */
#define ASM_GROW_RIM_WHY_STRIDE 16
#define ASM_FILL_MAX_AREA_CLOSED 1048576.0   /* the fill's size cap where the CT gate holds (rounds >= 2, the final fill) */
#define ASM_FILL_MAX_AREA 32768.0   /* two cubes' sheets: PHerc0358 4x5x5 piece 11 lost one whole cube chart (a ~128 x 128 hole) */
#define ASM_FILL_MAX_NODES 4294967295u   /* (v10) a grid's nodes: the growth record's 32-bit node index (the fill's
                                           * vertex ids are counted apart, alf_reserve; the paged grid holds the
                                           * sheet's pages, not the box's: v9x's 2^31 - 1 left a 32^3 giant ungrown) */
#define ASM_FILL_SOR_OMEGA 1.9
#define ASM_FILL_SOR_SWEEPS 4000
#define ASM_FILL_SOR_TOLERANCE 1e-3
/* v9p (2026-10-22): 1 = the fill's harmonic continuation (the hole fill, the gap fill after the growth) by one sparse
 * Cholesky per hole (TAUCS, exact); 0 = the SOR above (measured: 98% of the 4x5x5 round-2 hole time, and on a hole 1,000
 * nodes across its rate is ~0.9998 a sweep, so it stopped on its 1e-3 per-sweep change voxels short of the solution) */
#define ASM_FILL_EXACT 1
/* The fill's CLOSING (v7, asm_repair_layer_fill.inc alf_piece): the empty grid nodes inside the closing of radius
 * CLOSE_VOX of a piece's covered ones -- the open channels between two grown rims (the 4x5x5's "worm trails": 279, p50
 * ~10 vox across) and narrow bays -- fill as enclosed holes do.  The fill's GUARD: a node within ASM_GROW_OTHER_VOX of
 * another piece's surface or of its own folded past ASM_GROW_SELF_UV stays open, and a hole with more than CONFLICT_FRAC
 * of its nodes so stays open whole (no papyrus shown twice). */
#define ASM_FILL_CLOSE_VOX ASM_SOLID_CLOSE_VOX   /* v8 (was 6): the solid pass's closing, so the fill spans what it spanned */
/* The crack bridge of record (src/flatten/tifxyz_bridge.h; the user, 2026-11-02: "for the remaining cracks we should
 * adopt whatever standard growpatch used to patch cracks and be done with it", "and patch this into the close-up mode
 * too!"): every hole the sheet encloses is bridged with the sheet's harmonic continuation, and an open gap when it lies
 * in the closing of the sheet by this radius (vox): one GrowPatch step (the PHerc0306B winners' step_size 20), so
 * notches and bays narrower than two steps.  vmesh_tifxyz bridges by default (--no-bridge turns it off). */
#define TIFXYZ_BRIDGE_CLOSE_VOX  20.0f
/* The final fill's BRIDGE (2026-11-02; the user, for the big sheet's pages: "I would change the assembly engine's fill,
 * please"): the final fill -- the grow-join's fill-only pass and the one-pass fill without growth (ALF_CLOSE_BRIDGE) --
 * fills every node of a piece's holes that the border cannot reach without crossing the closing by this radius (the
 * enclosed holes and the gaps narrower than two GrowPatch steps) as the crack bridge does: no CT gate and no size cap.
 * The ASM_FILL_CLOSE_VOX closing's further bays (the worm trails) stay CT-gated; the guard and the stretch gate hold, and
 * a piece's fill never reaches another piece. */
#define ASM_FILL_BRIDGE_CLOSE_VOX TIFXYZ_BRIDGE_CLOSE_VOX
#define ASM_FILL_CONFLICT_FRAC 0.95   /* v9c (was 0.5): a hole stays open WHOLE only when nearly all of it is guarded -- at
                                      * 0.5 the 4x5x5's last round kept 1.24 M vox^2 open whole beside other regions, the
                                      * median hole of 10k+ vox^2 only 55% guarded.  v7c: 0.05 kept ~1 M vox^2 of 4x5x5 holes open whole (60% over another piece, 40% over
                                     * the piece's own fold); now the rest of a hole fills, its guarded nodes and a margin open */
#define ASM_FILL_GUARD_MARGIN 2   /* grid steps of open margin around the guard's nodes */
#define ASM_FILL_MAX_STRETCH 2.0   /* v7e: a fill membrane's 3-D step per grid step past this (sigma < 0.5) is stretched */
#define ASM_FILL_STRETCH_FRAC 0.1  /* ... at more than this share of a hole's nodes: the hole stays open */
/* The post-layout growth of every laid-out piece into the material the prediction missed (asm_piece_grow.inc,
 * 2026-10-21; the user: "going back *to* the volumetric data and also the predictions", "a recursive strategy for
 * bay-filling", fibres at the boundaries).  Measured on the PHerc0358 centred 4x5x5 (scratchpad evidence_calib.py):
 * past 3-16 vox of an open boundary 94-100% of points carry an F0 probability ridge >= 0.18 within +-2 vox (on the
 * sheet 100%), but so do 49-62% of points 5 vox OFF the sheet -- the layer comes from continuity: the snap takes the
 * ridge nearest the current surface (a ring step is one grid step, 1 vox).  RADII: the closing radii of
 * the recursive bay fill, then the whole layout box.  AMBIG: a second ridge within AMBIG_VOX at >= AMBIG_RATIO of the
 * chosen one's height (two sheets touching).  CT_GAP: both CT flanks within 1-2.5 vox this many grey brighter than the
 * ridge point (a merged band's ridge between its sheets).  FIBRE: where both see fibres (presence >= FIBRE_MIN) the
 * fibre axis may not turn by more than FIBRE_TURN_DEG in the tangent plane (fibre axes 5 vox apart agree within 15
 * deg for 86% along a sheet, 70-73% across to the next layer).  OTHER_VOX: no other laid-out piece's surface that
 * close (it already shows that papyrus); SELF_VOX / SELF_UV: no own surface that close in 3-D farther than SELF_UV in
 * the frame (a fold back, the same papyrus twice).  HASH_CELL: the surface point hash's cell. */
#define ASM_GROW_RADII { 8.0, 16.0, 32.0, 64.0, 128.0 }
#define ASM_GROW_MAX_RINGS 4096
#define ASM_GROW_SEARCH_VOX 4.0
#define ASM_GROW_STEP_VOX 0.5
#define ASM_GROW_P_LO 0.18
/* PROMINENCE over the higher of the two profile minima within PROM_REACH_VOX either side (the merged-band test: a
 * floor-crossing rule refused 56% of the 4x5x5's candidates, the crushed core's background sitting above 0.18; on
 * the sheet 93% stand out >= 0.04, 2.5-5 vox off it 2%) */
#define ASM_GROW_PROMINENCE 0.04
#define ASM_GROW_PROM_REACH_VOX 3.5
/* The band (v2; v1's per-node snaps gave the grown bake 50% more local texture, 5x5 std 12.2 vs the pieces' 8.2 on the
 * 4x5x5, filaments and ragged edges -- the user: "seems very inconsistent"): BAND grid steps are predicted at once
 * (depth by depth), each node reads its ridge within BAND_SNAP_VOX (weight its prominence / PROM_FULL, at most 1), and a
 * node grows where the solved surface lies within FIT_TOL of a ridge. */
#define ASM_GROW_BAND 6
#define ASM_GROW_BAND_SNAP_VOX 1.5   /* v9e's 2.0 (with P_LO 0.14) grew 1.9% more in round 1 of the 4x5x5 and joined 4 pairs, not 9 */
#define ASM_GROW_PROM_FULL 0.2
#define ASM_GROW_FIT_TOL 0.5
/* The band SOLVE (v4, 2026-10-21; the user on the v3 bakes: "there is still some 'grain' in here", then "make it a nice
 * clean solve, please - we should aim to balance normal preservation against the signal we found ... multiple
 * 'tracing runs'").  Measured on the 4x5x5 v3 growth: 10% of its grid edges were >= 3.3 vox long in 3-D for a 1 vox UV
 * step (the fill's p90 1.08), and its texture's 5x5 std rose with distance past the rim -- 9.7 at 3-6 px, 12.8 at 12-25,
 * 19.0 beyond 50 -- while the source's stays 8.1-8.3 at every depth inside its own rim: the extrapolation by the raw
 * Jacobian kept every snap's tilt as stretch, and the bake undersampled the CT there.  Smoothing along the normals alone
 * (arm grow4) made the surface as smooth as the pieces' (|normal Laplacian| 0.005 of the edge) and left the texture
 * unchanged (std 10.0).  Each band now minimizes, over its 3-D points X with the footprint fixed,
 *   sum w (n.(X - r))^2                                  the SIGNAL: the probability ridge r along the normal n;
 *   + METRIC sum_edges |T (X_j - X_i - R (u_j - u_i))|^2  the in-plane spacing: R the nearest orthonormal frame (the
 *                                                         polar factor of the Jacobian), T its tangent projector;
 *   + BEND sum |X_uu|^2 + 2 |X_uv|^2 + |X_vv|^2          NORMAL PRESERVATION: the thin plate, C1 from the piece;
 *   + PROX |X - X_prev|^2                                (definiteness where nothing else holds a node)
 * on TAUCS (sparse_solve.h), TRACE_RUNS times: each run re-traces the ridge along the current surface's normals (Cauchy
 * weight 1 / (1 + (s / TRACE_SIGMA)^2) after the first) and re-solves.  BEND = 2: below ~7 grid steps the surface
 * smooths the ridge, above it follows (the balance 2 pi (BEND / w)^(1/4)).  Predictions extrapolate by R, not J.  A node
 * whose grid edge to a held neighbour is stretched past STRETCH (or shrunk below 1 / STRETCH) is refused. */
#define ASM_GROW_METRIC 1.0
#define ASM_GROW_BEND 2.0
#define ASM_GROW_PROX 1e-4
#define ASM_GROW_TRACE_RUNS 3
#define ASM_GROW_TRACE_SIGMA 0.5
#define ASM_GROW_STRETCH 1.3
/* THREADS: the growth's workers (alf_grow_all), each piece on chunk caches of its own (the probability and the scan up
 * to 1 GB each; the fibre field's three, read only where a node is accepted, FIBRE_CACHE_SLOTS chunks, 256 MB); v5b
 * grew the 4x5x5 in 151 s on 16 (its largest pieces), and the 21^3 ribbon holds ~110x its area.  (2026-10-27,
 * vesuvius-c-22) A CEILING, not the team: alf_threads() = min(this, OpenMP's maximum, $VESUVIUS_THREADS), so the job's
 * admitted thread budget sets the team (it was 24 whatever the budget: the 32-thread continuations gained nothing, and
 * the join waves, growth, SOLID and births sat on 24 of SPICYBOY's 64 cores).  The output does not depend on the team
 * (ordered admission and merges); memory does -- each worker holds its own arena and the growth admits more pieces at
 * once -- so a job's memory claim follows the threads it asks for. */
#define ASM_GROW_THREADS 128
/* the targeted growth's fixed team and per-thread buffers (asm_grow_target*.inc), unchanged at the old 24 */
#define ASM_GROW_TARGET_THREADS 24
#define ASM_GROW_FIBRE_CACHE_SLOTS 128
/* MEMORY (v9w, 2026-10-23): the worker 21^3 v9t2m run peaked at 578 GB resident in round 2's growth (64 threads, each on a
 * joined group of up to 375 M grid nodes; 335 GB in round 1); a 32^3's groups are ~3.5x those.  A fill or growth piece
 * starts when its grid's estimated working set (W x H nodes at BYTES_PER_NODE) and the running pieces' fit
 * MEM_FRACTION of the memory available at the phase's start, or alone; pieces are admitted in their order.  Scheduling
 * only: the output is unchanged.  (v9x) Per node, after the v9x diet (node lists the size of their use, the fibre cache by
 * node, the closing's distances as float, the outside floods on rings): alf_piece's P, owner, state and closing 18 B +
 * apg_piece's flags, band index and front marks 10 B + a level's closing 4 B = 32 B, and the piece's own hash and growth
 * record (a round-1 growth of ~1.3x a footprint of ~8% of its grid: ~9 B a grid node), rounded up; a fill-only grid
 * 22 B + its holes.  Each is what the piece allocates: only what it touches is resident (Linux and Windows both hand
 * out untouched pages lazily). */
#define ASM_GROW_BYTES_PER_NODE 48
#define ASM_FILL_BYTES_PER_NODE 32
#define ASM_GROW_MEM_FRACTION 0.70
/* a growth thread's probability and CT handles each cache at most this many 128^3 chunks (256 MB; the zarr default of
 * 512 = 1 GB each, x 64 threads = 128 GB of caches); the fill phase's CT handle the same (v9w) */
#define ASM_GROW_EVIDENCE_CACHE_SLOTS 128
/* (2026-10-28, vesuvius-c-22) a band of at least this many nodes reads its evidence in chunk order (apg_chunk_order; exact:
 * the order of reads, never their values) */
#define ASM_GROW_CHUNK_ORDER_MIN 256
/* (2026-10-27, vesuvius-c-22) The growth phase's evidence reads.  PHerc0306B 32^3 round 1 loaded 58.6 M chunks (114 TiB) for
 * 459,863 pieces dispatched in area order, and a load cost 1.7 ms of a thread at 32 threads on SPICYBOY, 70% of it fresh
 * pages.  KEEP: each evidence volume's family keeps up to this many GiB of chunks no worker pins, and recycles the buffers
 * it drops, while the pieces grow (ZarrU8_set_retention); the growth budget leaves it out.  DISPATCH: 1 = the pieces under
 * 1/(BIG_SHARE x threads) of the round's summed grids follow the large ones in the Morton order of their charts' box centre
 * (alf_growth_dispatch), so the pieces growing side by side read neighbouring chunks; 0 = the area order.  Both exact. */
#define ASM_GROW_EVIDENCE_KEEP_GIB 2.0
#define ASM_GROW_DISPATCH_BY_PLACE 1
#define ASM_GROW_DISPATCH_BIG_SHARE 64.0
#define ASM_GROW_INNER_MIN_NODES 2048   /* v9m: a band this large reads its ridges on borrowed threads */
#define ASM_GROW_INNER_CACHE_SLOTS 32   /* v9m: a borrowed thread's own chunk cache, per volume (128^3 chunks: 64 MB) */
#define ASM_GROW_INNER_MAX 16   /* v9k: at most this many threads on one band solve's blocks (the pool's idle ones, once no
                                * piece waits) */
/* BEYOND (v5, 2026-10-21): growth past the layout box.  The v4 growth on the 4x5x5 reached 43% of its pieces' box
 * perimeter (median; 41 of 54 pieces >= 30%), the material continuing past it.  When the layout can make room (the
 * winding ribbon: one row), the growing phase's grid extends past the box by BEYOND_FRAC of its longer side (at least
 * BEYOND_MIN, at most BEYOND_MAX vox), and the ribbon is re-packed: each region moves along the row by the growth of
 * those before it and up by its own below the row -- a translation, so every metric and seam the pack certified holds. */
/* GAP_CLOSE (v5b, 2026-10-21; the user on the v5 bakes: "*significant* expansion and it all looks like good, valid
 * papyrus ... I do see that we have lots of little holes and strips and things and we should plan to leverage our
 * existing fill in order to try to fix it"): the growth's last level is the closing of radius GAP_CLOSE grid steps --
 * strips a few nodes wide between accepted surface, where the F0 ridge broke between fibre bundles (the combs of the
 * v5 bakes) -- solved without a signal (thin plate + metric), kept unless the F0 profile puts the sheet elsewhere; then
 * the fill's own harmonic continuation (ASM_FILL_SOR_*) runs over the grown piece's enclosed holes (up to
 * ASM_FILL_MAX_AREA).  Both keep a node only where the growth's guards pass. */
#define ASM_GROW_GAP_CLOSE 3.0
#define ASM_GROW_BEYOND_FRAC 0.5
#define ASM_GROW_BEYOND_MIN 64.0
#define ASM_GROW_BEYOND_MAX 1024.0
#define ASM_GROW_AMBIG_VOX 2.5
#define ASM_GROW_AMBIG_RATIO 0.8
#define ASM_GROW_CT_GAP 30.0   /* fires on 5% of on-sheet mesh vertices (14% at 10 grey: a mesh in the dip between a sheet's two fibre layers) */
#define ASM_GROW_FIBRE_MIN 0.5
#define ASM_GROW_FIBRE_TURN_DEG 30.0
/* (v11h, the user 2026-10-23: CT-led growth where F0 is silent, "yes, gated") a band node with NO F0 ridge in its search
 * window may still grow onto the raw CT's papyrus band along its normal: the CT sampled every ASM_GROW_STEP_VOX within
 * +-CT_BAND_SEARCH_VOX, bright = at least CT_BAND_FRAC x the CT at the node's known neighbours (the papyrus beside it),
 * the bright run nearest the solved surface is the band; it must be ONE sheet (width within [MIN, MAX], inside the
 * window), its centre within CT_BAND_TOL_VOX of the surface, no other run within CT_BAND_AMBIG_VOX of its edges
 * (touching sheets), and the fibre presence there at least ASM_GROW_FIBRE_MIN; the fibre-turn test and every guard then
 * apply as to a ridge.  Counted apart (ct_band / ct_no_fibre in piece_grow.json) so the A/B can see it.  0 = off. */
#define ASM_GROW_CT_BAND 0               /* MEASURED OFF (4x5x5 gj66 vs gj64, 2026-10-23): 36 k nodes = 0.2% of the growth (0.4% of the
                                          * F0-silent candidates) at +26% wall (724 vs 576 s), area / material / gain unchanged; the
                                          * code and its selftest stay for a looser gate to be measured */
#define ASM_GROW_CT_BAND_SEARCH_VOX 8.0
#define ASM_GROW_CT_BAND_FRAC 0.75
#define ASM_GROW_CT_BAND_MIN_VOX 3.0
#define ASM_GROW_CT_BAND_MAX_VOX 12.0
#define ASM_GROW_CT_BAND_TOL_VOX 1.0
#define ASM_GROW_CT_BAND_AMBIG_VOX 2.0
/* OTHER_VOX / SELF_VOX are the material-contact bound (v5c, 2026-10-21): the growth adds material to the assembled
 * sheet, so the fixed 4-voxel policy of placement, repair, workers and audits (ASM_MATERIAL_CONTACT_TOLERANCE_VOX)
 * holds for it too.  At 2 / 3 vox the grown 4x5x5, painted back into F0 and re-assembled, had 195 contacts (88k vox^2)
 * against the baseline's 48 (7k): grown sheets 2-4 vox from other pieces' are material contacts to the assembly. */
#define ASM_GROW_OTHER_VOX ASM_MATERIAL_CONTACT_TOLERANCE_VOX
#define ASM_GROW_SELF_VOX ASM_MATERIAL_CONTACT_TOLERANCE_VOX
/* ABSORB (v5d): a point of a chart the ribbon left out (under its minimum piece area) within OTHER_VOX of a growing node
 * is the same sheet -- the growth runs over the fragment -- when it lies within ABSORB_VOX of the node's tangent plane,
 * the next layer (a material contact) otherwise.  Same-sheet fragments lie on the F0 ridge the growth follows, well inside
 * 1.5 vox; the next layer lies a crushed wrap away (3 vox and more on the PHerc0358 4x5x5). */
#define ASM_GROW_ABSORB_VOX 1.5
#define ASM_GROW_SELF_UV 24.0
/* SELF_UV_GROWN (v5e, 2026-10-21): the piece's own GROWN nodes carry exact grid coordinates (1 vox, edges within
 * ASM_GROW_STRETCH), so a grown node within SELF_VOX of a candidate lies at most ~SELF_VOX * STRETCH = 5.2 grid steps away
 * unless the growth folds over itself.  At SELF_UV (24, the bound against the laid-out source, whose layout UV carries
 * the flattening's distortion) the v5c growth of the PHerc0358 4x5x5 left 104k vox^2 of grown faces within 4 vox of the
 * same piece's growth 12-24 vox away in the layout (47k within 2 vox; 0.3% of the growth) -- on the same CT layer: two
 * fronts of one piece meeting out of step around a hole, the same papyrus grown twice.  The user (2026-10-21): extra
 * material is "material that goes into another papyrus region or is garbage. Or, apparently, foldovers". */
#define ASM_GROW_SELF_UV_GROWN 8.0
#define ASM_GROW_DUP_RATIO 1.5       /* v8j: own material nearer in 3-D than this x its layout distance minus the slack is a
                                       duplicate for the growth (layout > 1.5 x 3-D + 2), whatever its distance */
#define ASM_GROW_DUP_SLACK_UV 2.0
/* GROW-JOIN ROUNDS (v6, 2026-10-22; asm_grow_join.inc).  The user: "if we now have meshes that can be joined post-growth
 * round (i.e. they now have a connection or an overlap), join them ... re-parameterize them after a join; and then
 * continue to try to apply growth to the new pieces".  ROUNDS at most; a round that joins nothing and grows less than
 * MIN_GAIN of the shown area ends them.
 * The JOIN gates, per piece pair, on its front records (one physical point in both layouts):
 *   MIN_CORR records at least (MAX_CORR used, an even subsample); the resolution records only the pruned nodes on the
 *   INTERFACE with the kept surface (the pruned interior measures the two growth grids' drift, not the seam);
 *   the rigid fit, TRIM of the worst residuals dropped, within the fixed seam bound (ASM_SEAM_TOLERANCE_VOX);
 *   UNIMODAL: each third of the front along its principal axis, fitted alone, within UNIMODAL_VOX at its centroid and
 *   UNIMODAL_DEG in rotation of the whole fit (a sheet switch inside a seam is bimodal -- relate's cross-wrap test);
 *   OVERLAP: placed by the fit, at most OVERLAP_FRAC of the smaller group's covered CELL_VOX cells on the other's,
 *   off a SEAM_BAND_VOX band around the records (stacked material, a fold, or two layouts no rigid fit reconciles). */
#define ASM_GROWJOIN_ROUNDS 6
#define ASM_GROWJOIN_MIN_GAIN 0.01
#define ASM_GROWJOIN_MIN_JOIN_FRAC 0.0    /* (v11i) ... and joined AT MOST this share of the groups (0.0 = none at all, the rule of
                                           * v7-v11h; 0.01 ends v9t2m's 21^3 after round 2: 7 joins of 1,050 groups and +0.5% in 1.4 h --
                                           * a measured trade to take once the 21^3 A/B of v11 is in) */
/* CANDIDATE FILL MODE (2026-10-24; asm_grow_target.inc, asm_grow_target_types.inc).  One user-tagged submission rectangle
 * (a target JSON as the ribbon case's last argument) whose pixels the rounds try to fill with real papyrus, with a record
 * (fill_target_<id>.json) and the target piece (target_piece_<id>.vmesh) beside the exports.  No constant below changes a
 * run without a target.  The user (2026-10-24): "pixels should only be black if, legitimately, no material exists on the CT
 * to fill them (i.e. it is a *real* material edge, rather than just 'hey we stopped connecting here')". */
#define ASM_TARGET_MATCH_VOX 2.0          /* a sample's ANCHOR: the nearest registered source vertex within this (a chart's vertex spacing
                                           * ~1 vox; half the 4-vox contact bound, so an anchor is never the next wrap) */
#define ASM_TARGET_MIN_ANCHORS 8          /* fewer anchors in the best group: the target is unresolved (a similarity needs 2; 8 makes
                                           * the trimmed fit and the vote mean something) */
#define ASM_TARGET_FIT_RMS_VOX 16.0       /* the trimmed similarity's rms bound, source px -> the group's layout: two flattenings of one
                                           * sheet by this engine differ by the SOLID pass's and the joins' non-rigid moves (a few vox
                                           * over a region); past 4 x the seam bound the rect is not one piece of this layout */
#define ASM_TARGET_SAME_SHEET_VOX ASM_SOLID_BLOCKER_SHEET_VOX   /* another group's point within this of the target's snapped surface along
                                           * its normal is the SAME SHEET (the hole ledger's rule; the next crushed wrap lies 3 vox and
                                           * more off); farther, an adjacent wrap: it blocks and the pixel is a legitimate edge */
#define ASM_TARGET_STALL_FRAC 0.005       /* the rounds end for a target when B's covered pixels gain under this share of B ... */
#define ASM_TARGET_STALL_ROUNDS 2         /* ... for this many rounds in a row (or at ASM_GROWJOIN_ROUNDS) */
#define ASM_TARGET_SCOPE_ACTIVE 1         /* SCOPE: with a target only the ACTIVE groups (the target's, the other groups the rect's samples
                                           * anchor in, the groups they join) grow, fill, solidify and join; every other group stays in the
                                           * hash as guard material (0: the whole box runs as before, the target first) */
#define ASM_TARGET_CT_BAND 1              /* hook 1: the CT band where F0 is silent (ASM_GROW_CT_BAND_*, measured neutral box-wide at
                                           * +26% time), for the target group only */
#define ASM_TARGET_ABSORB_PROVISIONAL 1   /* hook 2: another group's FILL / GROWTH / MEMBRANE point on the target's own sheet does not
                                           * block its growth or fill; the foreign provisional faces under it are trimmed, so no two copies
                                           * survive within the contact bound */
#define ASM_TARGET_ABSORB_SOURCE 0        /* never over another group's SOURCE faces (the meshes are the unit; two copies within 4 vox
                                           * could not be avoided): the join and the piece adoption are the remedy there */
#define ASM_TARGET_ADOPT 1                /* hook 3: a PIECE of another group lying on the target's sheet is joined alone when the group
                                           * pair refuses (the flex gates unchanged) */
#define ASM_TARGET_ADOPT_TRIES 8          /* adoption attempts per round, the pairs with most records first */
#define ASM_TARGET_PROBE_REACH_PX 48      /* the certificate's tangent-plane probe from the nearest frontier pixel reaches this far: on a wrap
                                           * of radius >= 500 vox the plane deviates d^2 / 1000 = 2.3 vox at 48 px, within the F0 search of
                                           * +-4 vox; past it the plane is a guess: UNREACHED (the pixel then inherits its frontier's class) */
#define ASM_TARGET_MAX_PX 268435456u      /* the coverage and certificate rasters' bound (B's bbox at 1 px a vox; the 80 cm^2 PHerc0358
                                           * candidate is ~92 M px) */
#define ASM_TARGET_EXPORT_RIBBON 0        /* with a target: 1 writes the whole ribbon's meshes as a plain run does (stage6_fill / grow /
                                           * filled.vmesh, the audited stage6_repaired.*: ~10 GB on the 21^3); 0 writes the target piece,
                                           * the records and the certificate only (the lane reads nothing else) */
#define ASM_TARGET_GROW_MARGIN_VOX 512.0  /* with a target: a piece opens growth seeds only beside known nodes within this margin of the
                                           * target samples' 3-D box -- every active group, the target's included (asm_piece_grow.inc, the
                                           * band seeds). Growth far from the rect serves no candidate; unbounded, the partner groups' growth
                                           * made the 21^3 rounds escalate 15 -> 39 -> 69 -> 130 min (orch 20688, 2026-10-24). <= 0 = unbounded */
#define ASM_TARGET_PIECE_GAP 0.0          /* the target piece re-packed at the ORIGIN: its uv bbox starts at (0, 0) like a production ribbon
                                           * (sheet_rawtex_grid origin_uv [0, 0]); the first delivery (2026-10-24, gap 32) failed the intake:
                                           * sheet_from_blocks requires a block ledger's origin_uv[0] == its first column */
#define ASM_GJ_HASH_USED_ONLY 0           /* A/B: the round hash from the vertices a face uses (dedup, trims and cuts leave orphan vertices
                                           * that guard as material in agj_hash_build); off = as before */
#define ASM_JOIN_MIN_CORR 40
#define ASM_JOIN_MAX_CORR 2048
#define ASM_JOIN_SMALL_PIECES 1           /* (2026-10-24) the record minimum scales with the smaller piece (asm_grow_join.inc, the 'few'
                                           * gate): ASM_JOIN_MIN_CORR_SCALE * sqrt(cells), clamped to [ASM_JOIN_MIN_CORR_SMALL, ASM_JOIN_MIN_CORR].
                                           * 0.8 * sqrt(2500) = 40 = the old minimum at the old 40,000 vox^2 minimum piece; the retained
                                           * fragments (board 82806) can only ever offer a few records: 110 of the 474 pairs touching the
                                           * PHerc0358 21^3 target were 'few' at a median of 9 records. 0 = the fixed minimum (A/B) */
#define ASM_JOIN_MIN_CORR_SMALL 8
#define ASM_JOIN_MIN_CORR_SCALE 0.8
#define ASM_JOIN_TRIM 0.2
#define ASM_JOIN_RMS_VOX ASM_SEAM_TOLERANCE_VOX
#define ASM_JOIN_UNIMODAL_VOX 3.0
#define ASM_JOIN_UNIMODAL_DEG 8.0
/* (2026-10-30, the user on the grow-join refusals: "is this some sampling bullshit?") EVIDENCE join gates
 * (asm_grow_join.inc agj_pair_eval_proposal).  FEW: at least ASM_JOIN_EVIDENCE_MIN_RECORDS records spread along a front
 * at least ASM_JOIN_EVIDENCE_MIN_EXTENT_VOX long (the equivalent length sqrt(12 x mean squared distance from the records'
 * centroid): a seam, not a point contact) instead of a record count scaled by the smaller piece (records are boundary
 * vertices or growth nodes: a count is a length in samples; 40 of them refused clean ~100-vox seams between big pieces).
 * The records' scatter is the rms gate's to judge: pe21's lever test (a rotation error from extent AND scatter, 1.5 deg)
 * refused 900-1,200 real short fronts a round on C4 and halved the joins.  THIRDS: each
 * third's RMS DISPLACEMENT (the whole motion against the third's own, over the third's records) against the unimodal vox
 * gate, ASM_JOIN_EVIDENCE_THIRD_MIN records a third -- instead of its rotation, which a third a few vox across cannot
 * measure: pe18's grow-join refused 71-84% of its unimodal pairs on rotation alone, most with the third's centroid within
 * 1 vox and a sub-voxel whole fit (7,289 of them "turned" >= 90 deg).  0 = the count/rotation gates; the experiment-only
 * VESUVIUS_GJ_JOIN_GATES=evidence|count overrides for an A/B. */
#define ASM_JOIN_EVIDENCE_GATES 0
#define ASM_JOIN_EVIDENCE_MIN_RECORDS 8
#define ASM_JOIN_EVIDENCE_MIN_EXTENT_VOX 16.0
#define ASM_JOIN_EVIDENCE_THIRD_MIN 3
/* (2026-10-30) with AGJ_EV_CAP16 the record minimum's upper clamp: pe18's grow-join refused 9-10 thousand pairs a strict round
 * as 'few' with 16-39 records (~80-200 vox of contact), 1,300-2,200 of them beside a piece of >= 1M vox^2 -- refused
 * only because the minimum climbs with the smaller piece to ASM_JOIN_MIN_CORR (40). */
#define ASM_JOIN_EVIDENCE_MIN_CORR_CAP 16
#define ASM_JOIN_CELL_VOX 4.0
#define ASM_JOIN_SEAM_BAND_VOX 8.0
#define ASM_JOIN_OVERLAP_FRAC 0.02
/* The DISTORTION FIX of every group each round (v7, asm_grow_join.inc agj_fix_group): its charts rasterized onto a
 * PROXY_VOX grid in its layout (coarser past PROXY_TARGET_NODES nodes), one symmetric-Dirichlet SLIM (ala_slim, SLIM_ITERS
 * steps, SLIM_TOLERANCE relative drop above the isometric floor -- the layer assembly's ASM_LAYER_SLIM_*) against the
 * 3-D rest metric with every node a source chart covers HELD (a spring of PIN_FIXED: 1e4 times a node's own stiffness
 * of ~8 at an isometry, so a held node moves ~1e-4 of a free one), the displacement extended over the whole grid (the
 * nearest node's, then EXTEND_SMOOTH Gauss-Seidel sweeps), every fill and growth vertex moved bilinearly.  A node two
 * charts put farther apart than PROXY_CONFLICT_VOX in 3-D is left out; a proxy past PROXY_MAX_NODES grid nodes, or under
 * PROXY_MIN_FACES faces, stays as it is.
 * The NON-RIGID JOIN (v7, agj_flex_join), tried first for every pair whose rigid fit is within FLEX_MAX_RMS_VOX: both
 * layouts in windows FLEX_WINDOW_VOX past the records (the clipped sides held), FLEX_ITERS SLIM steps with the records
 * as seam rows (ASM_LAYER_SEAM_WEIGHT), the rows past FLEX_DROP x the median residual (and FLEX_DROP_MIN_VOX) dropped
 * once, at most ASM_JOIN_TRIM of them; joined when the rows' rms is within FLEX_RMS_VOX and their 90th percentile within
 * the seam bound ASM_JOIN_RMS_VOX, the windows' area outside the FLEX_BAND isometry band grows by at most FLEX_BAD_FRAC of
 * the smaller window, and the overlap test passes (ASM_JOIN_OVERLAP_FRAC). */
#define ASM_GJ_PROXY_VOX 4.0
#define ASM_GJ_PROXY_TARGET_NODES 400000.0
#define ASM_GJ_PROXY_MAX_NODES 60000000u
#define ASM_GJ_PROXY_MIN_FACES 32
#define ASM_GJ_PROXY_CONFLICT_VOX 1.5
#define ASM_GJ_SLIM_ITERS ASM_LAYER_SLIM_ITERS
#define ASM_GJ_SLIM_TOLERANCE ASM_LAYER_SLIM_TOLERANCE
#define ASM_GJ_PIN_FIXED 1e5
/* A source triangle sound before a proxy transfer must remain sound afterwards.
 * Zero is retained only for the measured diagnostic comparison. */
#define ASM_GJ_FINE_TRANSFER_GUARD 1
/* (2026-11-01, PHerc0358 fragmentation; flex2) the WHOLE join's FINE POLISH (VESUVIUS_GJ_FINE_POLISH=1; 0 = off, the default
 * until its A/B): a source chart that a whole join's proxy transfer leaves failing agj_fine_check -- a face leaving the 25%
 * band, an already-bad face worsened, or (when the chart certificate regresses) faces dropping out of within10 -- is POLISHED
 * before the check: those faces and ASM_GJ_FINE_POLISH_RINGS vertex rings around them are re-solved by SLIM
 * (SlimRefine_run_double: symmetric Dirichlet on the 3-D rest metric) with the patch's rim pinned at the transfer, the rest of
 * the chart left at it.  The check then judges the polished chart (nothing it tests is waived), and the contact transaction
 * and the commit take exactly the polished vertices (the proxies' override table).  A reversed or invalid face is not
 * polished (the check refuses as before).  Measured 2026-11-01: pe18's 39,443 whole-join refusals (0306B 32^3) held 7
 * reversals and ~140 seam regressions; the rest were metric only -- 17,022 an already-bad face moved outward by more than
 * 1e-8 (AsmMetric_face_preserved) -- a median of 9 faces of tens of thousands. */
#define ASM_GJ_FINE_POLISH 0
#define ASM_GJ_FINE_POLISH_RINGS 3
#define ASM_GJ_FINE_POLISH_ITERS 20
#define ASM_GJ_FINE_POLISH_MAX_FACES 20000   /* a patch past this many faces is not polished: the check decides as before */
/* (2026-11-02, flex4) the GENERATED-material polish in a non-rigid join's final transaction (VESUVIUS_GJ_GEN_POLISH=1; 0 = off,
 * the default until its A/B): the growth and fill faces the join's displacement takes out of the native [0.5, 2] envelope
 * (or flips) are re-solved by the same patch SLIM (agj_patch_polish) in the transaction's trial; the material check and the
 * contact walk then judge it as before.  flex2's 0358 round 1: 55 of 92 big-big seam solves that passed were refused there. */
#define ASM_GJ_GEN_POLISH 0
/* (2026-11-01, flex2) VESUVIUS_GJ_WHOLE=1: whole joins in EVERY round, as the 10-24 engine tried them (v9a; pe22: relaxed
 * rounds only, from a budget of 0), for a seam the rigid gates refused on its rms or its thirds with ASM_RELAX_WHOLE_MIN_RECORDS
 * records or more, from a per-round budget of ASM_GJ_WHOLE_SWITCH_BUDGET tries unless VESUVIUS_GJ_WHOLE_PER_ROUND gives one
 * (largest support first; the rest deferred to the next round, not refused).  The user, 2026-11-01 23:15 EST: "if you need
 * my approval for whole joins, go for it". */
#define ASM_GJ_WHOLE_SWITCH_BUDGET 40000
#define ASM_GJ_PIN_FREE 1e-4   /* every other node's spring toward its start: ~1e-5 of its stiffness, nothing against a
                                * seam's or a drift's few vox, but a swing of an arm about a thin neck (gj5 moved growth
                                * up to 374 vox) costs more than it relieves */
#define ASM_GJ_FIX_GROUPS 0   /* the per-group fix each round: measured dead on the 4x5x5 -- GLOBAL (gj5: growth moved up to
                              * 374 vox and own folds; gj6: 45 of 54 groups laid over themselves) and LOCAL, only near faces
                              * past FIX_BAND (gj18: 29 of 54 groups laid over themselves, moves up to 103 vox, 7 -> 5 joins):
                              * the growth's stretch tail is the surface's own, not a layout error -- kept in-tree, off */
#define ASM_GJ_FIX_BAND 0.25   /* a proxy face past 25% of an isometry (either singular value) frees its neighbourhood */
#define ASM_GJ_FIX_REACH_VOX 16.0   /* ... within 16 vox; every other node held */
#define ASM_GJ_FIX_OVERLAP_FACES 16   /* a group's fix refused when it lays more proxy faces over others than before */
#define ASM_GJ_EXTEND_SMOOTH 8   /* (retired by v8k: the extension now solves to ASM_GJ_EXTEND_TOL_VOX) */
#define ASM_GJ_EXTEND_SWEEPS 4000   /* v8k: SOR sweeps of the harmonic displacement extension, at most */
#define ASM_GJ_EXTEND_TOL_VOX 1e-3   /* ... until no node changes by more than this */
#define ASM_JOIN_FLEX_MAX_RMS_VOX 12.0   /* v7d (was 16): on the 21^3 round 1, 131 of 135 non-rigid joins started within 12 vox;
                                        * the attempts past it cost ~30% of the step and joined 4 */
#define ASM_GJ_FLEX_WINDOW_VOX 128.0
#define ASM_GJ_FLEX_ITERS 24
#define ASM_GJ_FLEX_DROP 3.0
#define ASM_GJ_FLEX_DROP_MIN_VOX 2.0
#define ASM_GJ_FLEX_RMS_VOX 1.5
#define ASM_GJ_FLEX_BAND 0.10
#define ASM_GJ_FLEX_BAD_FRAC 0.02
#define ASM_GJ_WAVE_PAIRS 2048   /* the join step's pairs evaluated in parallel at once (on distinct groups), then merged in order;
                                * v7d (was 96): a wave waits for its slowest pair (up to 156 s on the 21^3), so 96-pair waves
                                * kept 11-13% of the threads busy */
#define ASM_GJ_FLEX_TARGET_NODES 150000.0   /* a non-rigid join's window proxies coarsen past this many nodes */
#define ASM_JOIN_CLUSTER_VOX 24.0   /* v7f: a pair's records within this of each other (a side) are one CONTACT ZONE */
#define ASM_JOIN_MIRROR 1   /* v8g: a pair whose records fit only by a reflection (a crushed loop's fold) may join through the
                                non-rigid join and its gates; 0 = the v6..v8f rule (never a reflection) */
#define ASM_JOIN_MAX_ZONES 3   /* the largest zones tried alone when the whole record set does not join */
/* (v11i) the parallel-layer test before any join solve (agj_parallel_layer): the other group's surface points within REACH of
 * a record lie mostly OFF this group's plane -> the next wrap pressed against it, no join (verdict parallel_layer).  Measured
 * 2026-10-23: on the 4x5x5 every rms / whole_stacked refusal was such a pair; on the 21^3 those refusals took 94% of the
 * join step's 19 CPU-h of SLIM solves.  Never for a mirrored fit (a fold's layers are parallel too). */
#define ASM_JOIN_PARALLEL_GATE 0          /* 0 = MEASURE ONLY: layer_share / layer_off go to grow_joins.csv for every pair, no pair is
                                           * refused (the 21^3 of 2026-10-23 night: the gate's recall and precision at scale, read from
                                           * the ledger before it decides); 1 = refuse (gj67: identical meshes to gj64, 24 pairs skipped) */
#define ASM_JOIN_PARALLEL_MEASURE 0       /* (2026-10-27, join_fast_v1) with the gate off, measure it anyway (1, a 3-D hash gather
                                           * per record for the ledger) or not (0: the ledger's layer_share / layer_off read -1) */
#define ASM_JOIN_PARALLEL_REACH_VOX 16.0  /* the other group's points this far from the record's point are judged */
#define ASM_JOIN_PARALLEL_OFF_VOX 4.0     /* a median |offset| from the plane at least this = beside, not on, the sheet */
#define ASM_JOIN_PARALLEL_SHARE 0.5       /* of the records with the other group near them, this share off the plane */
#define ASM_JOIN_PARALLEL_MIN_RECORDS 24  /* records judged (a plane found) before the test may speak */
#define ASM_GJ_WHOLE 0   /* v9a: a pair the windowed join and the contact zones refuse is joined over both WHOLE groups
                         * (agj_flex_join, whole): no window, the source free, the same gates; 0 = v8m.  (2026-10-27,
                         * join_fast_v1) OFF: on the 32^3 gjd2 runs 0358 / 0306B round 0 tried 20,137 / 28,499 whole joins
                         * in 56,288 / 128,650 CPU-s for 0 / 1 joins; round 1 (in part) 7,628 / 7,943 proposals, none
                         * joined, ~2/3 of the join step's CPU (the user: one join pass under 30 minutes on SPICYBOY) */
#define ASM_GJ_JOIN_FIBRE 0   /* (2026-10-27, join_fast_v1) the join's final transaction samples both groups' SD2 fibre and
                               * refuses any regressed observation (aft_check): 0 = not measured -- the user: "we *can* fix
                               * fiber alignment in post like what the close-ups are doing".  That zero-tolerance contract
                               * refused 87% of the rigid and ~100% of the non-rigid proposals of the 32^3 round 1 (any turn
                               * regresses about half of a piece's observations); 1 = the join_memory_v1 behaviour */
#define ASM_GJ_FLEX 0   /* (2026-10-27, join_fast_v1) the join step's non-rigid (seam re-parameterizing SLIM) and contact-zone tries:
                         * 0 = rigid joins only.  Measured on the 0306B 32^3 round-1 bench (its first wave, the 2,048 largest
                         * pairs): 2,630 of ~3,700 CPU-s in those solves for 14 joins against 448 rigid ones; 1 = try them */
#define ASM_GJ_UNION_BY_SIZE 1   /* (2026-10-27, join_fast_v1) a rigid merge moves the group with fewer cells into the other's
                                  * frame (by the join's motion or its inverse); 0 = b into a always (a giant b moved, its cells
                                  * re-keyed and re-sorted, at every join it made) */
#define ASM_GJ_OVERLAP_SMALL 1   /* (2026-10-27, join_fast_v1) the rigid gates' overlap test moves the group with fewer cells (a by
                                  * the inverse motion when b is larger); 0 = always b's (the 0306B round-1 bench's last 5% of pairs
                                  * paired giant groups one a wave, ~15 of its 45 minutes) */
#define ASM_GJ_MEMBERS_SORTED 0   /* (2026-10-27, join_fast_v1) a group's member list in chart order (a sort per pair); 0 = in its
                                   * pieces' order -- every reader takes it as a set (the contact tree numbers its faces in list
                                   * order), and a giant group's sort ran once per pair */
#define ASM_GJ_CONTACT_MOVING 1   /* (2026-10-27, join_fast_v1) a rigid join's contact transaction walks only the pairs with a face
                                   * of the moved group (AsmContacts_active_faces): the fixed group's own pairs lie bit for bit the
                                   * same before and after, never new and never worse, so the verdict is the full transaction's (the
                                   * walk budget counts the kept pairs); 0 = every pair, twice */
#define ASM_GJ_TX_TEAM_MAX 4   /* (2026-10-27, join_fast_v1) a wave with at most this many final transactions runs them one at a
                                * time, each with its tree and walks on the round's team: the step's tail is a giant group's
                                * pairs in waves of their own, one large transaction each on one thread (0306B 32^3 round 1:
                                * 90.8% -> 100% of the pairs took 1,150 of 2,700 s); 0 = always one each, on the team */
#define ASM_GJ_CUT_INDEX 1   /* (2026-10-27, join_fast_v1) a transaction's material map reads its charts' intrachart cuts by a
                              * per-round index (AsmField_material_map_rels, the same map); 0 = every relation of the run, per
                              * transaction */
/* (2026-10-28, relax pilot) ROUND-KEYED RELAXATION.  The user: "three rounds strict (to get us where we are here) and then
 * slowly relax, with per-component full slim optimization and seam welds (for internal seams - i.e. faces that should be
 * joined but aren't within the same sheet) between rounds"; goal: "fix merging of larger sheets together; unjoined cube
 * mesh fragments causing rectangular holes in papyrus; and unjoined internal papyrus seams".  Rounds count from 0; before
 * ASM_RELAX_FROM_ROUND every gate above holds; round r >= it takes level min(r - ASM_RELAX_FROM_ROUND + 1, ASM_RELAX_LEVELS)
 * (VESUVIUS_RELAX_PILOT=0: level 0 always, the A/B control).  Each table: levels 1..ASM_RELAX_LEVELS. */
#define ASM_RELAX_FROM_ROUND 4
#define ASM_RELAX_LEVELS 3
#define ASM_RELAX_JOIN_RMS_VOX {5.0, 6.0, 8.0}           /* the rigid fit's trimmed rms (strict: ASM_JOIN_RMS_VOX, 4) */
#define ASM_RELAX_UNIMODAL_VOX {3.5, 4.0, 5.0}           /* a third's centroid off the whole fit (strict 3) */
#define ASM_RELAX_UNIMODAL_DEG {10.0, 12.0, 16.0}        /* a third's turn off the whole fit (strict 8) */
#define ASM_RELAX_OVERLAP_FRAC {0.03, 0.04, 0.05}        /* the smaller group's cells on the other's (strict 0.02) */
#define ASM_RELAX_MIRROR_TIE 0.9   /* a reflected fit better by less than this share of the proper one (rms_m >= 0.9 rms) is a
                                    * tie -- records on one line fit both; C4/0306B 2026-10-28: 37-48% of the 'mirror' refusals
                                    * -- the proper fit goes on through the rigid gates (its overlap test tells the side) */
#define ASM_RELAX_SHORT 1          /* a front too short for 8 records per third (agj_unimodal) is judged by the rms gate alone:
                                    * the thirds test re-imposed a 24-record minimum over the 10-24 small-piece rule of 8 */
#define ASM_RELAX_FINE_FRAC {2e-5, 5e-5, 1e-4}   /* a transfer's fine regressions (faces leaving / worsening the 25% band
                                    * and source charts' 95%-within-10% certificates) tolerated per checked source face; never a
                                    * reversal, a non-finite or path-limited vertex, an invalid face or a required-seam regression */
#define ASM_RELAX_BAD_FRAC {0.0025, 0.005, 0.01} /* the SOLID solve's proxy area outside the 10% band may grow by this share
                                    * of the proxy (strict: not at all) */
#define ASM_RELAX_QUALITY_SLIVER_ALT 0.15        /* the mesh-quality pass (weld_cleanup on source charts): a face under this
                                                 * min-altitude (vox) is a sliver ... */
#define ASM_RELAX_QUALITY_MAX_COLLAPSE_VOX 1.5   /* ... and no collapsed edge is longer than this (the surface moves by at
                                                 * most that; the meshes' edges are ~1-4 vox) */
#define ASM_RELAX_STRAIN_MIN_AREA 0.1   /* relaxed rounds judge each vertex's RECOVERED strain (the area-weighted mean of its faces'
                                         * maps, agj_fine_check_recovered): a vertex whose faces hold under this (vox^2) has no
                                         * material to measure -- the needles of the mesher's clip lines */
/* SEAM WELDS (rounds >= ASM_RELAX_FROM_ROUND, the SOLID solve): two material nodes of one group's proxy that are ONE 3-D
 * place -- the other's surface within WELD_NORMAL_VOX of the node along its normal, within a cell of it along the sheet,
 * the two normals oriented alike (a fold's two layers face apart) -- but lie farther apart in the layout than in 3-D by
 * WELD_GAP (to WELD_MAX_VOX) are an internal seam: a row (ASM_LAYER_SEAM_WEIGHT x WELD_W_CELLS2 h^2) pulls the node onto the other
 * side's proxy triangle at that 3-D place */
#define ASM_RELAX_WELD_NORMAL_VOX 1.0
#define ASM_RELAX_WELD_GAP_VOX 2.0      /* the layout puts the two farther apart than in 3-D by at least this ... */
#define ASM_RELAX_WELD_GAP_CELLS 0.5    /* ... and this many cells (grid neighbours: layout ~ 3-D, up to the band's stretch;
                                       * C4 2026-10-29: a 2-cell floor found no seam -- rigid joins leave 2-8 vox) */
#define ASM_RELAX_WELD_MAX_VOX 64.0
#define ASM_RELAX_WELD_NORMAL_DOT 0.7
#define ASM_RELAX_WELD_W_CELLS2 0.5
#define ASM_RELAX_WELD_MAX_ROWS 200000
/* the WHOLE join for long seams (rounds >= ASM_RELAX_FROM_ROUND): a pair the rigid gates refuse on rms or thirds with at least
 * WHOLE_MIN_RECORDS records and a proper (unreflected) fit within ASM_GJ_WHOLE_MAX_RMS_VOX: two large layouts drift ~1-2%
 * apart along a seam thousands of vox long (0306B: rms 19-124 vox over 14k-42k records at a turn of 0-2 deg), which no rigid
 * motion closes.  At most WHOLE_PER_ROUND tries a round, the pairs with most records first (the rest: deferred, not refused) */
#define ASM_RELAX_WHOLE_MIN_RECORDS 200
/* (2026-10-30, pe22: the user approved pe20z, which ran with no whole joins) 0: a relaxed round tries none.  PHerc0306B 32^3
 * pe18's first relaxed round: 20,704 whole tries, 83,757 CPU-s, 58 joins (2,293 rigid joins beside them), and every one of
 * the 10,000 best-supported tries failed.  VESUVIUS_GJ_WHOLE_PER_ROUND=<n> restores a budget (was 40000). */
#define ASM_RELAX_WHOLE_PER_ROUND 0
#define ASM_GJ_RIGID_FIRST 1   /* (2026-10-27, join_fast_v1) a pair whose proper rigid fit passes the rigid gates (rms, thirds,
                                * overlap) joins rigidly at once; the non-rigid, zone and mirror tries run only where it does not
                                * (they ran first, for every pair within ASM_JOIN_FLEX_MAX_RMS_VOX); 0 = the join_memory_v1 order */
#define ASM_GJ_LOCAL_CONTACT 1   /* (2026-10-27, join_fast_v1) a rigid join's exact contact transaction holds only the charts
                                  * whose layout box comes within the contact tolerance of a chart of the other group (moved):
                                  * a rigid motion keeps every contact inside a group, so the verdict is the full one's; 0 =
                                  * every chart of both groups for every proposal (a copy, a build and two walks that grew with
                                  * the groups) */
#define ASM_GJ_WHOLE_TARGET_NODES 100000.0   /* ... each group's proxy coarsens past this many nodes */
#define ASM_GJ_WHOLE_MAX_CELLS 4000000.0   /* ... and past this many grid cells over its layout box (a sparse group) */
#define ASM_GJ_WHOLE_MAX_RMS_VOX 64.0   /* ... tried from a proper rigid fit of the records within this */
#define ASM_GJ_WHOLE_PRE_OVERLAP 0.10   /* v9b: ... not solved where the rigid fit already lays the groups over each other past
                                     * this share of the smaller (gj34: the 3 joined at <= 1%, the 86 refused at p10 21%) */
#define ASM_SOLID_CT_NODE_FRAC 0.0   /* v9h: OFF (0) -- v9c's 0.5 at +-3 vox filled voids between an opened trail's sides,
                                    * v9f's 0.75 at +-1 cut real fill (15% of source vertices peak under 112 within +-1);
                                    * the hole-median gate ASM_SOLID_CT_FRAC decides again.  v9f: a hole's node whose CT at
                                    * the membrane -- the peak within
                                      * ASM_SOLID_CT_NODE_REACH_VOX, the median over its 3 x 3 lattice block -- lies under
                                      * this x the piece's papyrus stays open; the rest fills (v8's hole-median gate retired) */
#define ASM_SOLID_CT_NODE_REACH_VOX 1   /* v9f (v9c 3): at 3 the two sides of an opened trail vouched for the void between */
#define ASM_SOLID_CT_NODE_STEP_VOX 2.0   /* v9f: the node test's lattice (a grid step at least) */
#define ASM_SOLID_DISP_TOL_CELLS 2.0   /* v9c: a solid node moves a chart vertex only within this many cells... */
#define ASM_SOLID_DISP_TOL_VOX 2.0     /* ... plus this of it in 3-D (its own sheet), and the carried displacement links
                                      * grid neighbours only that close in 3-D (an opened trail's sides are 38-65 apart) */
#define ASM_SOLID_DISP_RINGS 3   /* v9c: grid rings searched for a vertex's own-sheet node when its cell has none */
#define ASM_GJ_MEMO_GROWTH 0.25   /* v9c: a refused pair is evaluated again once its records grow by this share (or a group joins) */
#define ASM_SOLID_SNAP 0   /* v9j TRIAL, OFF in v9l: the solid pass snaps each hole's membrane onto the CT ridge -- 4x5x5 gj42: fill +0.63 M vox^2, holes 4.22 -> 4.03%, but fill within 5% of isometric 52 -> 38%, trails 107 -> 125, shown area unchanged; 1 = on */
#define ASM_SOLID_SNAP_ITERS 4   /* ... snap + relax rounds */
#define ASM_SOLID_SNAP_VOX 4.0   /* ... each round's search along the normal, +- */
#define ASM_SOLID_SNAP_PULL 4.0   /* ... grey per vox of distance against a far ridge */
#define ASM_SOLID_SNAP_ALPHA 0.5   /* ... the relax's pull toward the snapped point */
#define ASM_SOLID_SNAP_SMOOTH 20   /* ... relax sweeps per round */
/* v9t (2026-10-22, the user: "if a join is refused only for overlap, we should remove the overlap and join"): 1 = a join
 * whose overlap is not source on source trims the provisional faces in the overlap and joins; 0 = refuse (v9s) */
#define ASM_GJ_TRIM_OVERLAP 1
/* v9t2: an overlap cell is the same papyrus shown twice (trimmed) when the two sides' 3-D points lie within this; farther
 * apart it is two layers in one layout (a conflict: past ASM_JOIN_OVERLAP_FRAC of them the join refuses) */
#define ASM_GJ_TRIM_DUP_VOX ASM_MATERIAL_CONTACT_TOLERANCE_VOX
#define ASM_GJ_WHOLE_ITERS 32   /* ... SLIM iterations of the joint solve (each of its two passes) */
#define ASM_GJ_FLEX_MIN_ROWS 12   /* seam rows (one per proxy node, both ways) of a non-rigid join: ~24 vox of front at 4 vox
                                 * (a pair's records are one per growth node; 403 records of a 150 vox front made 37 rows) */
#define ASM_GJ_FLEX_REACH_CELLS 3   /* a seam row's node or face within 3 proxy cells of its record (the records lie in the gap
                                     * between the two fronts, past both proxies' rims; 1 built no rows on 66 of 98 4x5x5 pairs) */
#define ASM_GROW_HASH_CELL 4.0
/* Representation only: keep original hash keys/chains, store occupied heads.
 * Small private growth hashes retain the measured dense lookup path. */
#define ASM_GROW_SPARSE_HASH_MIN_POINTS 65536
/* The fibre frame of the winding ribbon (asm_fibre_frame.h, 2026-10-21; the user: "align all blocks going in ... such
 * that the principle fiber axis directions align with the X and Y axes (and such that the main lengthwise fiber
 * direction gets the X axis)").  A piece is turned only when its CT texture shows a fibre cross: the 4-fold coherence
 * |m4| / w of its gradient moments at least MIN_COHERENCE over at least MIN_NODES interior nodes.  The family nearest
 * the winding direction (+u) takes +u unless the cross lies within TIE_DEG of the diagonal, where the family with
 * more fibre energy takes it (PHerc0358's crosses sit 34-39 deg from the rows). */
#define ASM_FIBRE_MIN_COHERENCE 0.05
#define ASM_FIBRE_MIN_NODES 2000u
#define ASM_FIBRE_TIE_DEG 10.0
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
/* Dedicated source-path loop continuation; no changes to ordinary growth. */
#define ASM_REPAIR_LOOP_TARGET_SEC 900.0
#define ASM_REPAIR_LOOP_QUANTUM_SEC 120.0
#define ASM_REPAIR_LOOP_MAX_RINGS 3u
#define ASM_REPAIR_LOOP_PROGRESS_FRACTION 1e-4
#define ASM_REPAIR_LOOP_POSE_ITERATIONS 64
#define ASM_REPAIR_LOOP_POSE_SEC 30.0
/* Incident-source cavity fits start with the collar tested on the marked
 * small-rung holes. Complete rings remain subject to workspace accounting;
 * measured blockers may enlarge this initial neighborhood. */
#define ASM_REPAIR_INCIDENT_INITIAL_RINGS 4u
#define ASM_REPAIR_INCIDENT_QUANTUM_SEC 600.0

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
/* winding ribbon with wrap-index keys: the break between two regions on different wraps, in ribbon gaps; the gap
 * between two regions on one wrap is the measured arc between them (turns x 2 pi x radius), at most one turn */
#define ASM_READING_RIBBON_WRAP_BREAK 4.0

/* wrap_index.exe (src/assemble/asm_wrap_index.c): the post-assembly wrap index.  Pieces are atomic sites with one
 * integer gauge each; relations from relate's layer hits (k = the probe's crossing order; a pair closer than
 * ASM_WRAP_DUP_SPACING x the box's measured layer distance is a duplicate surface, k = 0) and candidate seams;
 * exact L1 synchronisation (src/common/l1sync.h).  Measured 2026-10-13 on the prototype: the distance "hole" rule
 * (order 1 at two spacings = a missing wrap) was wrong on ~85% of the pairs it fired on, and a 1-D CT layer count
 * along the probe cannot separate sheets 10-12 vox apart at 8.64 um; both stay out. */
#define ASM_WRAP_KEPT_AREA 40000.0        /* the minimum-piece rule: what the layout shows */
#define ASM_WRAP_CORE_RADIUS 64.0         /* charts nearer the axis carry no azimuth (= ASM_READING_CORE_RADIUS) */
#define ASM_WRAP_PROXIMITY_VOX 160.0      /* within-piece proximity edge for the azimuth lift (chart centroids) */
#define ASM_WRAP_DUP_SPACING 0.6          /* duplicate band in spacings (= ASM_WINDING_WALL_PITCH) */
#define ASM_WRAP_SPACING_FALLBACK 12.0    /* when relate measured no layer distance */
#define ASM_WRAP_PHASE_RESIDUAL 0.25      /* turns; a vote whose lifted-azimuth difference is this far from an integer is dropped */
#define ASM_WRAP_AGREE_MIN 0.6            /* vote agreement for an eligible relation */
#define ASM_WRAP_ALT_SHARE 0.25           /* a credible alternative target satisfies the relation too */
#define ASM_WRAP_CONFIDENT 0.8            /* site satisfaction for a confident index */
#define ASM_WRAP_WEIGHT_SCALE 1000.0      /* capacity units per unit weight in the circulation */
#define ASM_WRAP_NEIGHBOUR_VOX 140.0      /* kept pieces with charts this close are spatial neighbours */
#define ASM_WRAP_DELAMINATION_HITS 8      /* duplicate hits between two sites that make a delamination defect */
#define ASM_WRAP_SECTORS 36               /* azimuth sectors for a wrap's coverage */
/* A probe that crosses k meshed surfaces but travels well beyond k spacings may have passed a wrap the prediction
 * missed (measured on 1218 21^3: big pieces one wrap apart in one place read two wraps 23-25 vox apart elsewhere).
 * The hit casts a fractional vote between k and k+1 along a ramp of the distance in spacings, and the exact solve
 * arbitrates; a relation's credible alternative target is re-picked for ASM_WRAP_ALT_ROUNDS rounds. */
#define ASM_WRAP_HOLE_RAMP_START 0.3      /* ratio - k at which the k+1 vote starts */
#define ASM_WRAP_HOLE_RAMP_WIDTH 0.8      /* ratio - k at which it reaches full weight (start + width) */
#define ASM_WRAP_ALT_ROUNDS 3
#define ASM_WRAP_WITHIN_BOOST 4.0         /* audit mode (chart sites): weight multiplier on a piece's own seams */
/* Give a contact-only residual an early opportunity without consuming the
 * fitting fallback's whole quantum. These bound work, not material size. */
#define ASM_REPAIR_PRE_FIT_CLEARANCE_SEC 2.0
#define ASM_REPAIR_PRE_FIT_CLEARANCE_STEPS 8
#define ASM_REPAIR_PRE_FIT_CLEARANCE_SHARE 0.5
#define ASM_REGION_REFINE_ESTIMATE_FLOOR_SEC 1.0
#define ASM_REGION_REFINE_GROWTH_SEC 5.0
#define ASM_REGION_REFINE_REGION_SEC 60.0
/* Refinement runs after every region of a worker has its baseline, so its
 * time is spare time.  1: each refinement call gets the larger of the fixed
 * floor above and a share of the worker's remaining time proportional to the
 * region's missing area among the regions still waiting; 0: the fixed floor
 * alone.  2026-09-23, 21x21x21 seam-gate run: the fixed 60 s capped 146 of
 * 625 refined regions, and the regions with the most frontier targets
 * (88-125) spent it all on the solve-free survey (0-2 admitted), so their
 * joint attempts with movable neighbours never ran, while the workers stopped
 * 2-44 min before the join deadline.  Measured 2026-09-23 on the same
 * inventory: 1 h budget 58.770% -> 60.753% (passing seams 57,930 -> 61,118,
 * pieces 2,155 -> 2,152, 0 overlaps; refinement admitted 2,092 charts instead of
 * 554); 5 h budget 64.087% (66,881 seams), baked and reviewed.  Default on. */
#define ASM_REGION_REFINE_SPARE_SHARE 1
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
/* Close loops before extending fronts.  The rigid-first growth drains every
 * rigid continuation of the region before it spends a repair, so a candidate
 * whose placed partners disagree by a few vox waits while the fronts around it
 * keep growing apart; when its repair comes they disagree by tens of vox and
 * the repair above (4-6 vox: 70 of 82 accepted; > 20: none) cannot close it.
 * 2026-09-23, 5 h 21x21x21 run, holes of the five largest pieces: about half
 * failed their first (rigid) attempt by under 8 vox of seam rms with no
 * contact, and waited a median 900-2,700 attempts for their first repair;
 * hole 67582 (region 399) failed first on a 188 vox^2 sliver (0.9% of it) and
 * its partners ended 20-78 vox apart.  1: take candidates by anchor count
 * first, a rigid attempt before a repair at equal anchors, so a chart with two
 * or more placed partners is repaired before any one-anchor chart extends a
 * front.  Measured 2026-09-23 (1 h, pherc0139_21x21x21_closure_fresh_3600
 * against the walk-memo arm): 63.291% against 61.841% (+1.45 points), 66,366
 * passing seams against 63,696, 48,332 placed charts against 47,241, 2,155
 * pieces, zero overlap and zero strict metric failures; the growth alone
 * places 5.0% more area for 20% more growth time, charts never admitted on
 * seams fall 3,043 -> 2,452, and the five largest pieces keep 460 holes
 * against 688.  On. */
#define ASM_FRONTIER_CLOSURE_FIRST 1
/* Advance the front evenly.  Among candidates with the same anchor count and
 * action, the growth took the largest chart first, so it grew tendrils and
 * passed over charts beside its own seed; their far neighbours were then placed
 * around long loops and arrived with the loop's drift.  2026-09-23, 1 h
 * closure-first arm: holes waited a median 67/47/26 attempts on the frontier
 * before their first try in regions 399/397/1180, admitted charts 8/7/6; hole
 * 46318 (region 399, beside the seed) was first tried at attempt 293 with its
 * two anchors 78.7 vox apart, placed along paths of 28 and 18 charts that
 * left and re-entered its z range (1.3% drift over a ~6,000-vox loop).
 * 1: at equal anchors and action, the oldest candidacy first, then area.
 * A/B pending. */
#define ASM_FRONTIER_COMPACT 0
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
/* User-directed four-voxel material-contact policy, reaffirmed 2026-10-24.
 * The exporter's contested-pixel test measures a separate raster condition. */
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
/* Fields' contact walks skip pairs inside charts certified embedded before
 * each walk (asm_contacts_charts.inc; E18, 2026-10-05: 93% of a correction's
 * pair tests were same-chart neighbours). The audit's own walk stays full. */
#define ASM_CONTACT_EMBEDDED_PRUNING 1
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
/* Automatic metric recovery uses the caller's shared deadline. Standalone
 * repairs without one get this wall allowance, never a mesh-size rejection.
 * The 0483A 38-chart control first passes at step 83: the former fixed 40
 * steps discarded continued progress. Stop as soon as the retained original-
 * face/seam archive qualifies; explicit diagnostic step budgets still apply. */
#define ASM_RESTORATION_STRETCH_SECONDS 120.0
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
/* (2026-11-02, bottom-up speed lane, vesuvius-c-4c) Measured closure pace of the bottom-up's complete-component join
 * restorations (ahb_restore_join only; every other restoration caller is unchanged). After each accepted closure
 * step, the seam violation's geometric pace over the last WINDOW accepted steps is carried through every closure
 * iteration the ladder has left (all remaining levels at their full budget, so the projection never charges a level
 * that would stop early); when even that leaves the violation above VOX after at least MIN_STEPS accepted steps, the
 * restoration ends with its retained archive, as a partial restoration ends after its last level. Measured on the
 * PHerc0358 C4 escalation (12 restorations): one 49-chart, 58,911-face restoration ran 389 of the round's 416 s
 * closing a 298-vox violation at 1-2% per step (132 vox after 36 steps, partial). Replayed offline on the traces of
 * C4 and of the PHerc1203 core crop (296 restorations, 38 qualified): after 2 steps one qualifying ladder still
 * projected 15.4 vox (94.6 -> 85.5 vox, then it accelerated), so evidence starts at 6 accepted steps, where every
 * qualifying ladder projects <= 2.5 vox: VOX 16 is a 6x margin, and the rule still saves 81% of C4's restoration time
 * (the 298-vox ladder ends at step 6). VES_ASSEMBLY_RESTORE_PROGRESS=0 turns it off, =1 on;
 * "on,window,min_steps,vox" (e.g. 1,6,6,16) sets the rule for an A/B. */
#define ASM_RESTORATION_PROGRESS_STOP 1
#define ASM_RESTORATION_PROGRESS_WINDOW 6
#define ASM_RESTORATION_PROGRESS_MIN_STEPS 6
#define ASM_RESTORATION_PROGRESS_VOX 16.0
/* (2026-11-03, the unified engine of record; vesuvius-c-4c's rule, default ON on the user's ruling "a well defined algorithm
 * of this sort will actually start measuring improvement and knows when to give up") A join restoration whose contact
 * separation failed with contacts left ends there (closure and the post-closure clearance skipped; the archive restored as on
 * any other end): a result with contacts is never adopted. Measured byte-identical deliverables on the PHerc1203 core crop
 * (29227 vs 29115: 257/257 such restorations, 1.62x faster) and on C4 (no case). VES_ASSEMBLY_RESTORE_GIVE_UP=0 is the A/B
 * control; =1 forces it on. */
#define ASM_REPAIR_RESTORE_GIVE_UP 1
/* (2026-11-03, after engines-of-record-20261103; vesuvius-c-4c's closure stall, default ON like the give-up) A join
 * restoration's seam closure ends when it stalls above the seam tolerance (ASM_CLOSURE_STALL_RATIO, ASM_CLOSURE_STALL_RUN).
 * Measured on the engine of record's own PHerc1203 core crop and C4 before it became the default (the changelog). Under
 * VES_ASSEMBLY_WORK_ALLOWANCE the work a stopped closure saves stays with its target (shared with the re-flatten), so an
 * allowance run may differ. VES_ASSEMBLY_CLOSURE_STALL=0 is the A/B control; =1 forces it on. */
#define ASM_REPAIR_CLOSURE_STALL 1
/* (2026-11-05, vesuvius-c-4c; the user via vesuvius-c-28: "Yes, get things fast, please") In the bottom-up's restorations (the
 * ones that set opts.restore_progress: complete-component join restorations and the overlap fix's contact completion), a
 * closure QP that the active set stops at its step-work cap (ASQP_MAX_STEP_WORK, steps x coordinates) ends the closure
 * ladder as its measured pace would: no OSQP fallback step, no further iterations, the stretch skipped, the retained archive
 * kept. A work cap is a solver-work bound, not a wall-clock interruption; a deadline-stopped solve is unchanged. Measured
 * on the PHerc1203 core crop with held vetoes + the overlap fix (32481): the run's one capped restoration (213,650
 * coordinates, round 54) ran six capped QPs, 7,530 s of a 28,218 s run, before its pace ended it, and its join was
 * refused (conflicts 1 -> 1); the held-vetoes run (32244) and 0358 C4 have no capped QP, so they are unchanged.
 * VES_ASSEMBLY_RESTORE_WORK_STOP=0 is the A/B control; =1 forces it on. */
#define ASM_RESTORATION_WORK_CAP_STOP 1
/* (2026-11-05, vesuvius-c-4c; the user's rule of 2026-10-19: wall time is for scheduling and cancellation, never evidence
 * of a geometric refusal) Under a work budget, the metric-band refinement (amb_refine_region_budget) ignores its wall
 * deadline and ends on its work bounds (SLIM iteration caps, apr_solve's step counts). The bottom-up's leaf recoveries and
 * cut leaves had inherited a 45 s wall deadline (start + patch_seconds) whose expiry refused the leaf; it never fired on
 * PHerc0358 32^3 run 1, C4 or the PHerc1203 crop, so those are unchanged. VES_ASSEMBLY_RECOVERY_NO_WALL=0 is the A/B
 * control. */
#define ASM_REPAIR_RECOVERY_NO_WALL 1

/* (2026-11-02, hybrid re-flatten, vesuvius-c-bd; docs/hybrid-bottom-up-reflatten-2026-11-02.md) In the join phase's
 * escalation round, a seam-dominated plan whose correction ladder left conflicts is re-flattened by the layer assembly's
 * joint symmetric-Dirichlet SLIM on a band of 1, 2, 4, ... seam hops around the conflicts (the rest of the union held),
 * then the complete union once under the face cap; measured, verified and judged exactly as a ladder level. Mode 1 runs
 * it before the complete-component restoration, mode 2 after it; 0 = off (byte-identical to the engine before it).
 * VES_ASSEMBLY_REFLATTEN=<mode>[,<reseed>[,<hops>[,<max faces>[,<widen>]]]] overrides for an A/B (=0 is the control).
 * DEFAULT mode 1, reseed 1 (the user, 2026-11-02 ~21:50 EST: "Make mode 1 with reseed 1 the default"), after the 1203
 * core crop A/B against vesuvius-c-4c's deterministic control: the same largest core region (72.96M vox^2), merger
 * quality (0.0498% jumps), audit and winding audit, with the join phase 20% faster (7,002 vs 8,754 s at 16 threads);
 * reseed 1 beat reseed 0 on time (-15%), stacked pairs recognised (30 vs 18) and lost no merge. On C4 (PHerc0358 crop)
 * mode 1 was outcome-neutral and certified 3 of 12 stalled unions itself. */
#define ASM_REPAIR_HIERARCHY_REFLATTEN 1
/* Versioned chart flag ASM_CHART_CONNECTION_150 persists this policy. Do not change its meaning. */
#define ASM_CONNECTION_METRIC_RATIO 1.5
#define ASM_REPAIR_HIERARCHY_REFLATTEN_RESEED 1       /* 1: the layer assembly's Procrustes re-seed of the band along its seams */
#define ASM_REPAIR_HIERARCHY_REFLATTEN_HOPS 4         /* widest band around the conflicts (1, 2, 4 seam hops) */
#define ASM_REPAIR_HIERARCHY_REFLATTEN_MAX_FACES 400000 /* the complete union only under this many faces (crop: 400k+ restorations 0/57) */
#define ASM_REPAIR_HIERARCHY_REFLATTEN_WIDEN 1        /* wider levels allowed after one that did not improve the best state */
#define ASM_REPAIR_HIERARCHY_REFLATTEN_PIN 1e5        /* the spring holding a chart outside the band (ASM_GJ_PIN_FIXED); snapped back exactly */
#define ASM_REPAIR_HIERARCHY_REFLATTEN_ITERS ASM_LAYER_SOURCE_SLIM_ITERS
/* (2026-11-04, vesuvius-c-4c; the user: "then go fix the overlap refusal!") THE OVERLAP FIX. On the PHerc1203 core crop
 * (engine-of-record defaults, job 31467) 75% of the assembler's compute went to 2,076 joins the 3-D winding check accepted
 * and the flat layout then refused for overlap or seam misfit; the re-flatten that can re-lay such a union ran only in the
 * join phase's escalation (529 attempts, 78 certified), and 1,346 join-phase rigid fits were refused as "stacked" on their
 * 2-D overlap alone. Bits:
 *   1  an overlap is answered by re-flattening in EVERY phase: a correction whose best state still has contact edges, in a
 *      complete union the stacked-layer certificate found unfused, gets the joint SLIM re-flatten (band of 1, 2, 4 hops,
 *      then the complete union under ASM_REPAIR_HIERARCHY_REFLATTEN_MAX_FACES) before it is refused or ejects charts; a band
 *      level that did not improve goes straight to the complete union once (C4: 17 of 22 overlap re-flattens had ended
 *      after two band levels, never reaching it); the re-flatten's contact completion ends like a join restoration (the
 *      give-up after a failed separation, the closure stall: on the crop one completion's closure ran ~280 s per step at
 *      0.02% gain on a 126,661-face union). Each level is judged exactly as a ladder level (ahb_judge, ahb_better):
 *      nothing is adopted that the union certificate does not certify as better. Needs a re-flatten mode
 *      (ASM_REPAIR_HIERARCHY_REFLATTEN).
 *   2  the join phase's stacked refusal (ASM_REPAIR_HIERARCHY_JOIN_STACKED) defers to 3-D: a rigid fit overlapping past a
 *      quarter of its smaller side goes to the correction when the certificate is live, finds no fused wall or duplicated
 *      surface in the union, and no contacting chart pair is a relate layer pair ("UV overlap alone does not prove a
 *      physical layer fusion", as the rigid-only rule already reads under the connection policy).
 * DEFAULT 3, both bits (the user, 2026-11-04 ~20:00 EST via vesuvius-c-28: "4c's overlap fix should also be integrated").
 * Measured: C4 alone, overlap refusals 22 -> 12 and ejected area 27k -> 14k vox^2; PHerc1203 crop with held vetoes,
 * rounds 1-5, overlap refusals 945 -> 782 and ejected area 16.8M -> 15.6M vox^2, at +12,029 thread-s of re-flattening.
 * VES_ASSEMBLY_OVERLAP_FIX=0 is the A/B control (the record before it). */
#define ASM_REPAIR_HIERARCHY_OVERLAP_FIX 3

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

/* ---- sheet_ids: piece ID labels and the cheat sheet (2026-10-07) --------------------------------
 * The strip ledger's piece index is the ONE id every stage uses (the annotator, the lead lists, the
 * hand-offs); sheet_ids stamps it on every view we hand out and names it in every frame (strip page,
 * sheet grid, tifxyz column block).  Glyphs are a 5x7 bitmap font scaled by SHEET_IDS_GLYPH_SCALE on a
 * full-resolution raster and by max(1, SHEET_IDS_GLYPH_SCALE / downsample) on downsampled views (a 1/2
 * strip page -> 28 px tall, a 1/4 block view -> 14 px, a 1/20 preview -> 7 px). */
#define SHEET_IDS_GLYPH_SCALE 8
#define SHEET_IDS_LABEL_INSET_PX 2        /* the label's backing box sits this far inside the piece's rectangle */
#define SHEET_IDS_BLOCK_PNG_DOWNSAMPLE 4  /* the burned-in block views (CT, ink) */
#define SHEET_IDS_OVERLAY_ROWS_PER_STRIP 256
#define SHEET_IDS_OVERLAY_GLYPH 255       /* overlay rasters: glyph pixels */
#define SHEET_IDS_OVERLAY_BACKING 64      /* the label's backing box */
#define SHEET_IDS_OVERLAY_RECT 128        /* the piece's bounding rectangle outline */

/* ---- sheet_labels: the annotator's labels on the sheet's own frames (2026-10-07) --------------------
 * Label crops (one 0/255 PNG per class per strip-page line) go back through the strip ledger onto the strip
 * page and onto each tifxyz column block's sheet-grid window, class by class; the quick-look preview codes
 * the classes (ink over not-ink over unsure) with these values. */
#define SHEET_LABELS_CODE_INK 255
#define SHEET_LABELS_CODE_NOTINK 128
#define SHEET_LABELS_CODE_UNSURE 64
#define SHEET_LABELS_ROWS_PER_STRIP 256

/* ---- ink_closeup: one continuous, isometric close-up of an ink region (2026-09-29) ----------------
 * src/flatten/closeup_surface.{h,c} (fused surface + flattening), closeup_adopt.{h,c} (the reduced
 * placement: nearby charts joined by 3-D contact), ink_letters.{h,c} (letter boxes, rows, the row
 * rectification warp), src/tools/ink_closeup.c.  Regime: 8-9 um scans, 1 px = 1 vox sheets, charts of
 * the First Letters 10^3 assemblies (PHerc0343_c dragon, the first user).
 *
 * Fused surface: every observed chart pixel (the layout's own rasterisation, 1 px) is an observation;
 * nodes every GRID_PX take a Gaussian-weighted local quadric (sigma = FIT_PX / 2) of the observations
 * within FIT_PX, reweighted ROBUST_ROUNDS times by a Cauchy weight of scale ROBUST_VOX, so chart steps
 * (1-3 vox, the dragon's per-cube trim gaps) become one surface and a stray other-wrap observation
 * (>= 10 vox off) carries no weight.  Nodes with no observation within DATA_REACH_PX are FILL nodes up
 * to FILL_PX from the data (holes and borders), fitted from the data nodes within a radius of
 * 1.5 x the fill distance + FILL_FIT_MIN_PX, at most FILL_FIT_MAX_PX: a quadric continues the sheet's
 * curvature (the apron's measurement: 0.3 vox 17 px out on a radius-100 turn). */
/* closeup_repair (src/flatten/closeup_repair.c, 2026-10-12): the PHerc0211 submission surfaces' defects.
 * A DUPLICATE is stitch_audit.py's: within DUP_VOX in 3-D of a vertex more than DUP_PX away on the surface.
 * A FLAP is a connected set of observed vertices facing away from the axis, of at least FLAP_MIN_VERTS
 * vertices (~vox^2) with a mean facing (normal . unit direction to the axis) of at most -FLAP_FACING: an
 * edge-on sheet (|facing| small) stays. Fill facing away by more than FILL_FACING goes. */
#define CLOSEUP_REPAIR_DUP_VOX 2.0
#define CLOSEUP_REPAIR_DUP_PX 64.0
#define CLOSEUP_REPAIR_FLAP_MIN_VERTS 2000
#define CLOSEUP_REPAIR_FLAP_FACING 0.25
#define CLOSEUP_REPAIR_FILL_FACING 0.0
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
/* Strict, then relaxed (2026-11-05; the PHerc0358 mf2 gate ablation, output/closeup_gate_ablation_20261105): the
 * close-ups stop where the mesh past their edge is fragments too small to reach ADOPT_MIN_CORR contacts (median 64
 * sampled vertices, 0 contacts).  Admitting them from the first pass let a fragment across a junction carry the
 * growth onto the next wrap, which then claimed regions of the frame first (13-22 vox moves of 15-37% of the
 * surface).  A completion chain with "relax_after_converged" runs the record's passes to their measured-gain stop
 * first, then continues with ADOPT_RELAXED_MIN_CORR contacts until the gain stops again: the strict surface holds the
 * frame before any fragment is tried (it kept 100% of the staged surfaces within 3 vox, 4 of 4 measured).  The relaxed
 * passes' layer gate probes ADOPT_RELAXED_LAYER_VOX across the normal instead of ADOPT_LAYER_VOX: where they still came
 * round onto the next wrap (94bfeb: 9,913 vertices over the surface 0.06 turn away along it, one wrap pitch out), 96% of
 * the overlap lay 10-25 vox across -- 0358's wrap pitch, past the gate's 10 vox (set from a 10 vox case, 2026-10-15).
 * Every other gate is unchanged. */
#define CLOSEUP_ADOPT_RELAXED_MIN_CORR 3
#define CLOSEUP_ADOPT_RELAXED_LAYER_VOX 20.0
/* ...and the relaxed passes split a chart the conflict test refuses (adopt "split_conflicts", closeup_adopt.h): merged and
 * folded pool charts (our sheet, new papyrus, and a neighbouring wrap's part landing on occupied frame cells; the
 * decoupled take-in does not cut them) give their consistent part.  Only after the strict passes: split from the seed,
 * the split charts moved 4.6-11.2% of the staged surface > 10 vox (e88bda, 94bfeb, 398ca1, 94f554); from the strict
 * surface with the 20 vox layer guard, 0.0% moved and the growth rose x1.19 -> x1.37 (e88bda), x2.27 -> x3.26 (94bfeb). */
#define CLOSEUP_ADOPT_RELAXED_SPLIT 1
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
#define CLOSEUP_POOL_PAD_VOX 24.0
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

/* ---- sheet_reading --reading: each piece of a sheet the right way round (2026-10-04) ----------------------------
 * A piece's rows run toward the scroll's top or bottom by the sign of its median dz/drow over vertically adjacent
 * pixels of the sheet's geometry volume (sheet_layers --geometry).  Steps above DZ_MAX per row are seams or folds,
 * not the sheet's run; the median is read from a DZ_BIN histogram; fewer than MIN_PAIRS pairs leave the piece as is.
 * Regime: 1 px = 1 vox sheets (|dz/drow| ~ 0.9 on PHerc0343 pieces). */
#define SHEET_READING_DZ_MAX 4.0
#define SHEET_READING_DZ_BIN 0.01
#define SHEET_READING_MIN_PAIRS 64

/* ---- graceful stop of the bottom-up case (2026-10-04; user: "you should, in fact, do this") ---------------------
 * A file named ASM_REPAIR_STOP_FILE created in the case's output directory AFTER the case started (an older one is
 * ignored) winds the case down: every deadline of the case counts as passed at its next check (the file is polled at
 * most every ASM_REPAIR_STOP_POLL_SEC; a correction already running finishes its own budget), no new round, join
 * round or budget escalation starts, the reached state is saved for resuming (ASM_REPAIR_STOP_CHECKPOINT, read by
 * --bottom-up-case like hierarchy_state.asr) and the case finalizes as usual (proposal, audit, layout). */
#define ASM_REPAIR_STOP_FILE "STOP"
#define ASM_REPAIR_STOP_CHECKPOINT "hierarchy_state_stopped.asr"
#define ASM_REPAIR_STOP_POLL_SEC 2.0
/* (2026-11-03) a FINISHED bottom-up run (converged, not stopped, not a checkpoint-only or batch-preparing run) removes its
 * pre-join checkpoint hierarchy_state.asr once its results are written. The file is as large as proposal.asr (1.9 GB of a
 * PHerc1203 core crop run's 5.2 GB) and only resumes an unfinished run or replays the join phase. The user, on 144 GB of
 * crop runs on G:: "that is insane. Please make crops take less size." 1 keeps it (VES_ASSEMBLY_KEEP_STATE=0|1 overrides
 * it, e.g. for join-phase replays). */
#define ASM_REPAIR_KEEP_STATE 0

/* uv_extend (src/flatten/uv_extend.h, 2026-10-06): a good flattening (the base) grown onto an adjacent 3-D
 * surface by bounded-distortion incremental layout (Sorkine et al. 2002).  First regime: PHerc0211 squares
 * sheet piece 569 (base, ~1 vox mesh) onto a spiral-tracked tifxyz (nodes every 20 vox, subdivided to 5). */
#define UV_EXTEND_ANCHOR_TOL_VOX 3.0   /* extension vertex <= this along the base normal takes its UV (mesh-to-mesh
                                          offsets measured 1.1 vox median, 85% within 4 vox) */
#define UV_EXTEND_ANCHOR_TANGENT_VOX 1.5  /* ... and <= this along the surface (label_port's tangential bound); a
                                          vertex farther past the base's edge is laid out, not snapped to it */
#define UV_EXTEND_SIGMA_MAX 1.15       /* accepted faces: singular values within [1/1.15, 1.15] */
#define UV_EXTEND_RELAX_ITERS 6        /* local ARAP iterations per placed vertex */
#define UV_EXTEND_ATTEMPTS 3           /* failed placements (each on more support) before a vertex is blocked */
#define UV_EXTEND_SUBDIV 4             /* a tifxyz cell (20 vox at scale 0.05) is split 4 x 4 (5 vox triangles) */

/* ---- tifxyz_snap (src/flatten/tifxyz_recto.c, 2026-10-09): a close-up's tifxyz node grid snapped onto the papyrus
 * RECTO edge read in the RAW CT.  Regime: PHerc0211 fix2 First Letters close-ups at 1 node per voxel (9.36 um),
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

/* ---- tifxyz_snap --sheet (src/flatten/tifxyz_sheet.c, 2026-11-18): the recto face read at the SHEET's scale.
 * Regime: PHerc0358 First Letters candidates, close-up grids at 1 node per voxel (9.36 um), a sheet 8.5 vox thick
 * whose plies part (a seam on 68% of the rays, seam and gap confused ray by ray 21% of the time: tifxyz_recto's
 * prior on candidate 2), wraps 11 vox apart (p05 5.7).  Measured on candidate 2 (cu20261113T074959Z_7dab6c) with the
 * prototype these values come from (D:/vesuvius/experiments/2026-11-17_pherc0358_foldovers/scripts/
 * sheet_scale_snap.py): a face on 73% of the lattice nodes (the per-ray snap: 46%), the face 1.9 vox inward of the
 * shipped surface at the median (IQR 1.1..2.7), slope of the move p90 0.09 vox per node (the label snap: 0.33, its
 * limit); the V of line 134 read by the all-in model: left lobe 0.611 / right arm 0.869 (shipped surface 0.403 /
 * 0.706, label snap 0.443 / 0.880, the annotator's old surface 0.654 / 0.878).  Revalidate on another scan pitch,
 * sheet thickness or node pitch: every length below is in voxels or nodes of that regime. */
#define TXS_STRIDE 2                /* the lattice: every 2nd node (the averaged field is band-limited far below it) */
#define TXS_HALF_VOX 12             /* the slab's reach either side of the surface, 1 vox apart: one wrap each way */
#define TXS_NORMAL_SIGMA_PX 3.0     /* the rays' directions come from positions smoothed over this (parallel rays) */
#define TXS_SIGMA_PX 16.0           /* the averaging along the sheet: wider than a pocket or a strand (8-30 px on
                                     * candidate 2), narrower than the surface's own drift (50-300 px) */
#define TXS_MIN_PROM 20.0           /* grey: a face's band over its inward trough, on the AVERAGED profile (candidate
                                     * 2's faces: p05 22, p50 48, p95 96; an averaged seam stays under it) */
#define TXS_MIN_STEP 4.0            /* grey per vox: a face's steepest descent, on the averaged profile */
#define TXS_CREST_REACH 5           /* vox: the crest lies within this outward of the face, the trough as far inward */
#define TXS_MAX_FACES 6             /* faces kept per node (25 depths hold at most 6 bands 4 vox apart) */
#define TXS_START_REACH_VOX 6.0     /* the start is the median of the faces nearest the surface within this */
#define TXS_SEED_VOX 1.0            /* a node whose nearest face lies within this of the start is taken at once */
#define TXS_LINK_VOX 0.6            /* per lattice step: a neighbour's face within this of a taken one is the same face
                                     * going on.  Candidate 2's neighbouring faces differ by less than 0.11 vox on 90%
                                     * of the pairs and by more than 2 on 1.2%; only 0.2% lie between 0.6 and 2 */
#define TXS_WIDE_SIGMA_PX 64.0      /* the wider window the field hands over to where the sheet-scale one is empty */
#define TXS_PRIOR_W 0.05            /* the share of a full window at which the wider window counts as much as the
                                     * sheet-scale one (and the start as much as the wider one): continuous */
#define TXS_OUTER_ITERS 1           /* measure-and-move passes on the one slab.  A pass corrects the share a Gaussian
                                     * of TXS_SIGMA_PX passes of the surface's error (58% of a 96 px wave, 29% of a
                                     * 64 px one); more passes sharpen that (three: half of a 56 px wave).  ONE is the
                                     * measured form: on candidate 2 three passes read the V's lobe at 0.618 against
                                     * 0.611 (right arm 0.872 both) and made 2 islands where one makes none, with
                                     * the move's steepest slope 0.58 against 0.38 vox per node (2026-11-18) */
#define TXS_STEP_TOL 0.02           /* vox: a pass whose mean step is below this ends the passes */
#define TXS_CAP_VOX 6.0             /* the move's bound, continuous: x / (1 + (|x| / cap)^6)^(1/6), the identity to 2%
                                     * up to 3.5 vox.  The V's bump on candidate 2 asks for 5 vox at its p90; a bound
                                     * keeps the profile read inside the slab (its margin is this many voxels) */
#define TXS_INSET_VOX 1.5           /* tifxyz_snap --sheet --inset: the surface stops this far outward of the face,
                                     * where the mesher's surfaces the readers were trained on sat (tifxyz_recto's
                                     * prior: +1.6 vox on candidate 2, +1.3..1.5 on PHerc0211) */
#define TXS_TURN_SIGMA_PX 12.0      /* TifxyzSheet_turned: the sheet's own orientation is the normal of its
                                     * positions smoothed over this.  A quad is turned over when its own normal opposes
                                     * it: a fold of the grid smaller than this scale (a membrane across a crack whose
                                     * shores overlap).  A fold of the papyrus itself is larger and turns the smoothed
                                     * normal with it.  MEASURED 2026-11-18, PHerc0358 candidates 1 and 2: 33,238 and
                                     * 65,496 turned quads (0.11%, 0.18% of the sheet), 4.4% / 2.8% of the bridged
                                     * quads, 1.8% / 1.4% of the close-up's other fill, 0.02% of the charts, 0.0004% /
                                     * 0.03% of the laid patch; largest turned region 2,653 quads */
#define TXS_TURN_PASSES 6           /* ... with --drop-turned, repeated on what is left until a pass finds none (a
                                     * fold's nodes gone, the smoothed normal beside it changes): at most this many
                                     * passes.  Counting is the default: the turned quads lie in bridges over cracks
                                     * whose shores overlap, and taking them out re-opens holes the 2026-11-02 crack
                                     * rule keeps bridged (a hairline slit down the V of line 134, candidate 2) */
/* tifxyz_snap --sheet --fine: a second stage after the sheet-scale one, for the relief the sheet scale leaves.  WHY
 * (2026-11-18, PHerc0358 candidates 1 and 2): the material a close-up LAYS (sheet_lay: each cell on the nearest face
 * of the chart pool) stands in terraces of 2-5 vox over 16 nodes (range of the height over 16 nodes p50 2.0-2.3 vox,
 * p90 5.3-5.6, against 0.76 / 2.7 on source charts), the readers' ink on it falls to half 3 vox off its best depth
 * (flat from -4 to +2 on free charts), and a field of TXS_SIGMA_PX cannot follow a terrace.  The fine stage reads the
 * profiles averaged over TXS_FINE_SIGMA_PX at the surface the sheet stage left, takes on each ray the face nearest
 * the start within TXS_FINE_REACH_VOX (the sheet stage has chosen the band; inside this window there is no other
 * band, and the seam between the two plies lies 3-4 vox off), and moves by their Gaussian mean over the same scale,
 * bounded by TXS_FINE_CAP_VOX. */
#define TXS_FINE_SIGMA_PX 5.0
#define TXS_FINE_WIDE_SIGMA_PX 16.0 /* the fine field hands over to this window, then to the start, where it has no face */
#define TXS_FINE_REACH_VOX 2.5
#define TXS_FINE_CAP_VOX 2.5

/* Fibre-aligned re-flattening (fiber_flatten, src/flatten/fiber_frame.c; user 2026-10-15 "Do all the things" after the
 * probe: PHerc0211 line 11's 19,959 px close-up page is a 2,089 px arc by the SD2 fibre field and 30 px re-flattened
 * along the fibres; cand5's 1,946 px page 48 -> 7 px with no change in reading).  The values are the probe's that
 * measured it (reparam_v3.py, D:/vesuvius/experiments/2026-10-14_pherc0139_fiber_crossfield), on 9.4 um close-up
 * canvases at 1 node per voxel; revalidate on another node pitch. */
/* 2026-10-17 candidate: sparse mapped reads reduced RAM but stalled on the D:
 * output array. Retain the experiment disabled; buffered chunks remain the record. */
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

/* The close-up stage's placement in C (closeup_place.c, sheet_strip --closeup-place; 2026-10-28, the user: "We'd best
 * do the close-up stage" and "make sure results match our python outputs").  The values of closeup_splice.py
 * (DROP_SHARE .. CARRY_PX), label_port.py (NORMAL_TOL .. CONTINUITY) and annotator_compare.RegionIndex; the stage
 * keeps its Python placement until this engine is promoted, so the two must agree (closeup_place_ab.py). */
#define CLOSEUP_PLACE_MATCH_VOX     4.0   /* a box cell and a close-up cell this close in 3-D are one papyrus point */
#define CLOSEUP_PLACE_SAMPLE_PX     16    /* the box's papyrus sampled every this many px; the window planner's apron */
#define CLOSEUP_PLACE_MIN_MATCHED   0.3   /* below this share of the box's papyrus on the close-up: not staged */
#define CLOSEUP_PLACE_CARRY_MIN     0.9   /* a leaving piece must be this present in the close-up */
#define CLOSEUP_PLACE_CARRY_PX      512   /* the offset fit carries a sample this close to the median offset */
#define CLOSEUP_PLACE_CELL_STEP     2     /* every this-many-th close-up cell is matched */
#define CLOSEUP_PLACE_CONTINUITY    3.0   /* vox: a cell edge longer than this crosses a seam (no frame there) */
#define CLOSEUP_PLACE_NORMAL_TOL    4.0   /* physical match: surfaces this close along the normal ... */
#define CLOSEUP_PLACE_TANGENT_TOL   1.5   /* ... and this close along the surface ... */
#define CLOSEUP_PLACE_MIN_COS       0.7   /* ... with normals within ~45 degrees are one papyrus */
#define CLOSEUP_PLACE_INDEX_STRIDE  16    /* the physical index samples every this-many-th cell (4 under 1 Mpx) */
#define CLOSEUP_PLACE_INDEX_K       8     /* candidates per sample, within 2 strides */
#define CLOSEUP_PLACE_PROJECT_ITERS 2     /* tangent-plane projections from each candidate */
#define CLOSEUP_PLACE_AMBIGUOUS_VOX 1.5   /* two accepted surfaces this far apart along the normal: no match */
#define CLOSEUP_PLACE_FLIP_COS      0.5   /* |orientation| past this: an axis runs with / against the strip */
#define CLOSEUP_PLACE_DUP_STEP      4     /* the duplication check's cell lattice (DUP_STEP_PX) */
#define CLOSEUP_PLACE_DUP_MAX       0.25  /* the window's share on regions displayed elsewhere above which: refused */
#define CLOSEUP_PLACE_DUP_OWN_MIN   0.02  /* a region holding this share of the box-matched cells is the box's own */
/* the stage's signal audit (closeup_place_audit.inc; closeup_splice AUDIT_* .. CONTRAST_TOL and
 * closeup_signal_geometry LIMIT .. MIN_SAMPLES; user 2026-10-09: "make sure it doesn't *compress* signal") */
#define CLOSEUP_AUDIT_PX            8     /* the box's papyrus sampled every this many px */
#define CLOSEUP_AUDIT_GAP           4     /* samples this many steps apart give the local scale */
#define CLOSEUP_AUDIT_TILE          2048  /* the window matched in column tiles this wide */
#define CLOSEUP_AUDIT_VOX           1.0   /* pairs this close along the normal (0.75 px across) compare stacks and CT */
#define CLOSEUP_AUDIT_SQUEEZE       1.10  /* a cell whose px spans more than this many vox squeezes the papyrus */
#define CLOSEUP_AUDIT_MIN_PAIRS     500   /* fewer compared pairs: insufficient signal evidence */
#define CLOSEUP_AUDIT_SCALE_TOL     0.03  /* median scales within 1 +- this */
#define CLOSEUP_AUDIT_CONTRAST_TOL  0.10  /* spread ratios within 1 +- this */
#define CLOSEUP_GEOM_LIMIT          1.10  /* a cell's stretch beyond this (or under 1 / this) is distorted */
#define CLOSEUP_GEOM_RELATIVE_TOL   0.03  /* paired: and beyond the strip's own stretch by this */
#define CLOSEUP_GEOM_MAX_BAD_SHARE  0.05  /* at most this share distorted, globally or per tile */
#define CLOSEUP_GEOM_TILE_PX        256   /* the distortion's tiles */
#define CLOSEUP_GEOM_MIN_SAMPLES    64    /* fewer usable cells: unmeasured */

/* Only a completely observed 3-voxel halo can certify a mesh face as air. */
#define HOLDER_MESH_AIR_MARGIN_VOX 3
/* CT plate classifier at this scan's native voxel scale. Revalidate the normal
 * profiles and papyrus controls before using these bounds at another scale. */
#define HOLDER_SHEET_PROFILE_EXTENT 24.0
#define HOLDER_SHEET_PROFILE_STEP 0.5
#define HOLDER_SHEET_PROFILE_SAMPLES 97
#define HOLDER_SHEET_PROFILE_CENTER 48
#define HOLDER_SHEET_RAW_LOW 80.0
#define HOLDER_SHEET_RAW_HIGH 100.0
#define HOLDER_SHEET_WIDTH_LOW_MIN 7.0
#define HOLDER_SHEET_WIDTH_LOW_MAX 15.0
#define HOLDER_SHEET_WIDTH_HIGH_MIN 6.0
#define HOLDER_SHEET_WIDTH_HIGH_MAX 14.0
#define HOLDER_SHEET_WIDTH_DIFFERENCE 3.0
#define HOLDER_SHEET_MIN_COMPONENT_FACES 20
#define HOLDER_SHEET_MAX_SAMPLES 4096
#define HOLDER_SHEET_RADII {40.0,24.0,16.0,12.0}
#define HOLDER_SHEET_REACH {64.0,48.0,40.0,32.0}
#define HOLDER_SHEET_MIN_FACES {20,12,8,6}
#define HOLDER_SHEET_SEED_CELL_FRACTION 0.6
#define HOLDER_SHEET_SEED_ROUNDS 3
#define HOLDER_SHEET_MIN_AREA 256.0
#define HOLDER_SHEET_PLATE_AREA_FRACTION 0.8
#define HOLDER_SHEET_RESIDUAL_VOX 1.5
#define HOLDER_SHEET_NORMAL_COSINE 0.94
#define HOLDER_SHEET_REFIT_ROUNDS 4
#define HOLDER_SHEET_FIT_SCALE 128.0
#define HOLDER_SHEET_CONTEXT_HALO 32


#endif

/* SLIM-only source projection and union refinement, 2026-10-19. */
#define ASM_FLATTEN_SLIM_PRIMARY_ITERS 60

#define ASM_FLATTEN_SLIM_ENERGY_TOLERANCE 1e-10

/* The annotator pack builder, the native block merge and the region priors (vesuvius-c-3b, 2026-10-28):
 * src/common/annotator_pack.c (sheet_layers --annotator-pack; scripts/ink/readerv2_annotate.py build_region's pixel
 * work), src/common/sheet_merge.c (sheet_layers --merge-sheet-blocks). */
#ifndef PIPELINE_CONSTANTS_ANNOTATOR_PACK_INCLUDED
#define PIPELINE_CONSTANTS_ANNOTATOR_PACK_INCLUDED
#define ANNOTATOR_PACK_PASS_THREADS   8              /* chunk files read at once, in on-disk order (STACK_PASS_THREADS) */
#define ANNOTATOR_PACK_CT_HALF        4              /* a CT view: the max over the centre layer +- this (write_ct_view) */
#define ANNOTATOR_PACK_DEFLATE_LEVEL  6              /* sheet_ct.tif, valid.tif, valid.png: tifffile's / PIL's zlib level */
#define ANNOTATOR_PACK_STRIP_BYTES    262144u        /* sheet_ct.tif: max(1, this / row bytes) rows per strip (tifffile) */
#define ANNOTATOR_PACK_VALID_TILE     256u           /* valid.tif's tiles (ink_mask_view.write_validity) */
#define ANNOTATOR_PACK_PNG_IDAT       65536u         /* valid.png's IDAT chunks (PIL) */
#define ANNOTATOR_PACK_NPY_STEP       (64u << 20)    /* stack.npy's direct sequential writes (save_npy SAVE_STEP) */
#define ANNOTATOR_PACK_CACHE_BYTES    ((size_t)512 << 20)  /* a raster's decoded strips / tiles kept */
#define ANNOTATOR_PACK_DEFLATE_BUFFER ((size_t)256 << 20)  /* a TIFF's parallel deflate buffers at most */
/* the region job's priors (src/common/region_priors.c, grid_carve --umbilicus-rows / --pitch): region_job.py
 * umbilicus() / raw_slab / axial_center.section, and pitch() */
#define REGION_PRIORS_CUBE          128     /* RAW / prediction chunk side */
#define REGION_PRIORS_SLAB_THICK    8       /* raw_slab: the mean of this many L0 slices about a slab's centre */
#define REGION_PRIORS_DOWNSAMPLE    2       /* the structure tensor's grid: 2 x 2 means */
#define REGION_PRIORS_SIGMA_GRAD    1.0     /* structure(): the gaussian before np.gradient */
#define REGION_PRIORS_SIGMA_TENSOR  4.0     /* ... and on the tensor's products */
#define REGION_PRIORS_TRUNCATE      4.0     /* scipy gaussian_filter's truncate: radius int(this x sigma + 0.5) */
#define REGION_PRIORS_MIN_PX        2000    /* minimum coherent 2x pixels for a measured slab */
#define REGION_PRIORS_COH_MIN       0.3f    /* coherence above this (a float32 comparison, as numpy's) */
#define REGION_PRIORS_THR_MIN       20.0    /* papyrus: small > max(this, THR_FRAC x the THR_PCT percentile) */
#define REGION_PRIORS_THR_FRAC      0.35f
#define REGION_PRIORS_THR_PCT       60.0
#define REGION_PRIORS_PITCH_RAYS    96      /* pitch(): rays from the axis */
#define REGION_PRIORS_PITCH_R0      80.0    /* radii [R0, R1) step DR */
#define REGION_PRIORS_PITCH_R1      640.0
#define REGION_PRIORS_PITCH_DR      0.5
#define REGION_PRIORS_PITCH_DMIN    3.0     /* spacings kept: (DMIN, DMAX) */
#define REGION_PRIORS_PITCH_DMAX    80.0
#define REGION_PRIORS_PITCH_MIN_SAMPLES 50  /* fewer: no percentiles (region_job's strict default) */

/* ====================================================================
 * sheet_decouple (src/decouple/, 2026-11-02): search-based decoupling of
 * touching wraps in the prediction grid, between the fixer and the mesh
 * stage. REGIME: PHerc0358 at the 9 um cube grid (band thickness t_med ~4.5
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

/* ---- label_snap: the C port of scroll-label-snap's mesh snapper (vendor/scroll-label-snap @ 90de368e; the user,
 * 2026-11-04: "C port first", then a before / after snapped preview for every new close-up). Every value is upstream's
 * default (scroll_label_snap/core.py Params, tools/snap_segment.py) or the setting the PHerc1203 experiment ran
 * (output/label_snap_pherc1203_20261104); the port must reproduce the vendored tool, so change none of them without
 * re-running that A/B (output/label_snap_c_port_20261104/PLAN.md). ---- */
#define LSNAP_STRIDE            3       /* a close-up's one-voxel grid sampled every 3rd node = Params.spacing (3 voxels) */
#define LSNAP_TILE              160     /* snap_segment --tile at 3 voxels a vertex (its default 24 vertices x 20 voxels) */
#define LSNAP_OVERLAP           27      /* --overlap (its default 4 vertices x 20 voxels) */
#define LSNAP_MARGIN            24      /* snap_segment --margin: CT crop = the tile's valid vertices' bbox + this, voxels */
#define LSNAP_SAMPLE_TILES      12      /* --sample-tiles: the segment's face offset is the median of this many tiles' own */
#define LSNAP_SEED              0u      /* np.random.default_rng(0) picks those tiles */
#define LSNAP_SIGMA_CT          1.0     /* Params.sigma_ct: gaussian_filter of the crop (scipy: radius 4 sigma, reflect) */
#define LSNAP_T_MAX             4.0     /* Params.t_max: shift search each way, voxels */
#define LSNAP_T_STEP            0.5     /* Params.t_step: shift resolution, voxels (17 levels) */
#define LSNAP_EDGE_HALF         1.5     /* Params.edge_halfwidth: narrow step ct(t - h) - ct(t + h) */
#define LSNAP_EDGE_WIDE         3.5     /* edge_strength(wide=): papyrus behind over [t - 3.5, t - 0.5], gap ahead */
#define LSNAP_SMOOTH_W          0.25    /* Params.smooth_w: L1 smoothness per neighbour pair, per voxel (w = 0.125 a level) */
#define LSNAP_MAX_STEP          1.0     /* Params.max_step: hard limit on neighbours' shift difference, voxels (2 levels) */
#define LSNAP_PRIOR_MU          0.02    /* Params.prior_mu: pull toward the original surface, per voxel of shift */
#define LSNAP_TEMPLATE_W        2.0     /* Params.template_weight: the learned profile's weight */
#define LSNAP_TEMPLATE_HALF     4.0     /* template_scores(half=): the profile window, +-voxels */
#define LSNAP_TEMPLATE_MIN      100     /* the learned profile needs more movable samples than this */
#define LSNAP_REF_MAX           20000   /* template reference samples above this are sub-sampled (never at 160^2 tiles) */
#define LSNAP_BORDER            8       /* Params.border: samples this close to the crop's edge stay put */
#define LSNAP_CONV_REACH        4.0     /* Params.convention_reach: where to look for a sample's face, +-voxels */
#define LSNAP_CONV_STEP         0.25    /* estimate_convention's offset step, voxels */
#define LSNAP_INSIDE_PENALTY    2.0     /* Params.inside_penalty: moving outward into papyrus on both sides */
#define LSNAP_INSIDE_MARGIN     0.1     /* Params.inside_margin: 'papyrus' = above the mid level by this of the contrast */
#define LSNAP_INSIDE_REACH      2.5     /* inside_sheet(reach=): the means either side of the expected face, voxels */
#define LSNAP_REVERSE_MIN       0.5     /* Params.reverse_min: a clear face of the opposite polarity, normalised */
#define LSNAP_FORWARD_MAX       0.5     /* Params.forward_max: and no expected-polarity face this strong */
#define LSNAP_SMOOTH_BLOCK_SHIFT 5      /* the crop is smoothed lazily in 32^3 blocks where the rays read (bit-identical to the
                                         * whole crop); not a parameter of the snap, only of its memory and speed */
#define LSNAP_SMOOTH_CACHE_BLOCKS 512   /* smoothed blocks a tile keeps (64 MB, least recently used out): the rays are read
                                         * vertex by vertex, so a window row's ~60-100 blocks are what has to stay */

/* f0_boundary's extent mask (src/common/pred_extent.c, grid_carve --extent-mask; 2026-11-06, vesuvius-c-42 on
 * vesuvius-c-28's decision under the user's rule "We shouldn't hallucinate geometry; we should do zeroes"). With zeros
 * past the scan's extent, F0 paints a false sheet in the first voxels along the cut (measured on 20 real PHerc0358 cubes,
 * output/f0_boundary_20261105/REPORT.html: a gained-foreground rate of 0.24-0.49 within the band against ~0.04 beyond;
 * the band per edge geometry 6 / 0 / 8 / 4 voxels, so 8). F0's prediction (binary and probability) of a box target at
 * the volume's edge is zeroed within this many voxels of the volume's extent planes and everything past them, before the
 * fixer. REGIME: PHerc0358 at 9.362 um with the frozen C3-F0/200k (halo 32); re-measure for another model or scan. */
#define F0_EXTENT_BAND_VOX      8
/* closeup_ridgegrow (src/flatten/closeup_ridgegrow.c, 2026-11-06): a close-up grown into a bay of its canvas along
 * pred_ridge's sheet centres.  Prototypes (bayfill/ridge_grow_proto*.py): 4 px cells and a snap along the predicted normal
 * stalled ~120 vox past the rim with the predictions in AIR between layers (bayfill/stall_ct.py): a straight
 * extrapolation overshoots the bay's tight folds and the normal drifts; hence 2 px cells, a sphere snap scored by the
 * neighbour spacing, no bridging, and per-ring relaxation. */
#define CLOSEUP_RIDGEGROW_CELL 2.0          /* canvas cell, px (= CLOSEUP_GRID_PX) */
#define CLOSEUP_RIDGEGROW_SPHERE 2.5        /* snap: band voxels within this of the prediction (layers sit 4-5 vox apart) */
#define CLOSEUP_RIDGEGROW_RESNAP 1.5        /* relaxation re-snap radius */
#ifndef CLOSEUP_RIDGEGROW_FUSED_VOX
#define CLOSEUP_RIDGEGROW_FUSED_VOX 0.0     /* > 0: a snapped cell whose band run along the normal is longer than this sits in fused layers:
                                             * refused.  MEASURED NO GAIN 11-06 (bay v12 = v10 + 4.0: crack crossings per filled cell
                                             * 0.074 vs 0.076, fill 80.1% vs 80.9%): off */
#endif
#ifndef CLOSEUP_RIDGEGROW_AMBIG_VOX
#define CLOSEUP_RIDGEGROW_AMBIG_VOX 0.0     /* CANDIDATE, off (11-06: bay v11 = v10 + 2.5: crack crossings per filled cell 0.068 vs 0.076,
                                             * fill 79.3% vs 80.9%; untried on v9).  > 0: */
#endif
#define CLOSEUP_RIDGEGROW_TILT_DEG 25.0     /* a new cell: the fit's normal within this of its layer's (the band's PCA), or refused */
#define CLOSEUP_RIDGEGROW_TILT_RADIUS 3.0   /* ..the band voxels within this (vox) of the cell */
#define CLOSEUP_RIDGEGROW_SNAP_NORMAL 1.5   /* the snap: band voxels at most this far across the sheet from the prediction (layers 3-5 vox apart) */
#define CLOSEUP_RIDGEGROW_LATERAL_LAYER 2.0 /* commit: no known 4-neighbour more than this across the sheet (rows parting onto two layers) */
#define CLOSEUP_RIDGEGROW_SUBVOX 0.75       /* a snapped point moves at most this far sideways (vox) toward its step-consistent spot: the
                                             * band voxel is good to a voxel sideways (2026-11-06: integer snaps gave 2-vox cells steps of 1-3) */
#define CLOSEUP_RIDGEGROW_LO 0.6            /* the fit's cell step within [LO, HI] x the cell (the canvas is near-isometric) */
#define CLOSEUP_RIDGEGROW_HI 2.0         /* 1.5 stopped 62% of the bay frontier: crumpled papyrus at the crushed core runs longer than its canvas */
#define CLOSEUP_RIDGEGROW_STEP_TOL 0.6      /* every step from a known neighbour within this x its length of the expected step
                                             * vector (a length test alone let cells pile up where the band ends; 0.35
                                             * broke the selftest's U-bend; 0.5 stalled it at 110 degrees once the expected
                                             * length became the cell, 11-06 evening: the one-sided fit over-bends its
                                             * direction ~10 degrees on a 12-vox bend, an error of exactly 0.50).  1.2 vox
                                             * on a 2-vox cell, under a 3-4 vox jump to the next layer */
#define CLOSEUP_RIDGEGROW_ADVANCE 0.6      /* ..and advancing along it by at least this x max(its length, the cell): the canvas is near-
                                             * isometric, so a fit that absorbed a squeeze keeps an absolute floor.  Measured 11-06 evening
                                             * (with measured-spacing steps): 0.45 let the U-bend's end squeeze late columns onto the band's
                                             * last voxels (0.46 a cell); 0.7 broke the band end; 0.6 passes all three selftest cases.  The
                                             * relaxation keeps the same floor */
#ifndef CLOSEUP_RIDGEGROW_CLEAN
#define CLOSEUP_RIDGEGROW_CLEAN 0           /* 1: after the growth, clean holes where the fill crossed layers (CloseupRidgegrow_clean).
                                             * MEASURED 11-06 (bay v13 = v10 + clean): crack crossings per filled cell 0.065 vs 0.076
                                             * but the fill 55% vs 81% of the bay, still wormy: off */
#endif
#define CLOSEUP_RIDGEGROW_CLEAN_TILT_DEG 15.0  /* ..a grown cell more than this off its layer is removed (the coherent fill: p90 14 deg) */
#ifndef CLOSEUP_RIDGEGROW_BRIDGE
#define CLOSEUP_RIDGEGROW_BRIDGE 1          /* close the bay's cracks after the growth (CloseupRidgegrow_bridge; the user, 11-06 evening) */
#endif
#define CLOSEUP_RIDGEGROW_BRIDGE_SNAP 1.5   /* a bridged bay cell: the band within this (vox) along its normal, or it is reverted */
#define CLOSEUP_RIDGEGROW_BRIDGE_LAYER 2.0  /* ..and no positioned 4-neighbour further than this along its normal (layers sit 4-5 vox apart) */
#define CLOSEUP_RIDGEGROW_BRIDGE_STEP 2.0   /* ..nor further than this x the cell in 3-D (fronts parted more than a bridge spans) */
#define CLOSEUP_RIDGEGROW_PATCH_MAX_EDGE 3.0  /* the grown patch: no triangle with a 3-D edge over this x the cell (a tear stays a hole) */
#ifndef CLOSEUP_RIDGEGROW_RETRY_GAPS
#define CLOSEUP_RIDGEGROW_RETRY_GAPS 0      /* 1: a relaxed cell's empty neighbours are evaluated again (gaps retried before the rows part).
                                             * MEASURED 11-06 (bay v10 = v9 + retry): crack crossings per filled cell 0.076 vs 0.071,
                                             * fill 80.9% vs 80.0%: off.  The defaults are bay v9 (the tilt rule) */
#endif
#ifndef CLOSEUP_RIDGEGROW_HEAL_CYCLES
#define CLOSEUP_RIDGEGROW_HEAL_CYCLES 0     /* CANDIDATE (11-06 evening): after the growth stalls, relax every grown cell HEAL_ITERS times
                                             * (spreading the meeting fronts' mismatch over the fill) and grow again; 0 = off */
#endif
#define CLOSEUP_RIDGEGROW_HEAL_ITERS 10
#ifndef CLOSEUP_RIDGEGROW_SEAMS
#define CLOSEUP_RIDGEGROW_SEAMS 0          /* the seam rule (cells between two meeting fronts) is a CANDIDATE: on the smoke box it closed
                                             * 476 one-cell seams but grew 79.4% vs 83.0% and the channels (2-6 cells) stayed; a full-bay A/B
                                             * decides.  Build the candidate with /DCLOSEUP_RIDGEGROW_SEAMS=1 */
#endif
#define CLOSEUP_RIDGEGROW_SEAM_TOL 1.5      /* a cell between two meeting fronts: each step off its expected vector by at most this x the
                                             * cell ALONG the sheet (across it STEP_TOL still holds: the same layer only) */
#define CLOSEUP_RIDGEGROW_SEAM_ADVANCE 0.2  /* ..and advancing from every side by at least this x the step (fronts that passed each other
                                             * are not glued into a fold) */
#define CLOSEUP_RIDGEGROW_RHO 4             /* the quadratic fit's window radius, cells (the prediction, the normal and the steps' directions; their lengths are the window's measured spacing) */
#define CLOSEUP_RIDGEGROW_RELAX_RINGS 6     /* the last this many rings are relaxed after each ring */
#define CLOSEUP_RIDGEGROW_MAX_RINGS 4000
#define CLOSEUP_RIDGEGROW_MIN_KNOWN 8       /* known cells the fit needs */
#define CLOSEUP_RIDGEGROW_STACK_VOX 3.0     /* no grown cell within this (3-D) of a known or grown cell that lies more */
#define CLOSEUP_RIDGEGROW_STACK_CELLS 6     /* ..than this many cells away on the canvas: the same sheet laid twice (the
                                             * first C run: 86.5% of its cells had such a twin) */
/* the ordered growth (src/flatten/closeup_ridgegrow_ordered.inc, 2026-11-09): a cell is placed only where the band's
 * profile across the sheet says which sheet is its own, best first.  CANDIDATE: the ring tracer stays the default until
 * the controls and a bay/outward A/B decide (output/pherc0358_bay_extension_20261109). */
#ifndef CLOSEUP_RIDGEGROW_METHOD
#define CLOSEUP_RIDGEGROW_METHOD 0          /* 0 the ring tracer, 1 the ordered growth */
#endif
#define CLOSEUP_RIDGEGROW_ORD_SCAN 8.0      /* the profile reaches this far along the normal (vox); no second sheet inside it counts
                                             * as a margin of the scan.  MEASURED 11-09 on the 38 controls: 8 leaves 45,320 cells more
                                             * than 2.5 vox across the sheet from the reference, 12 leaves 113,764 (the wider scan
                                             * changes the order, and single entries onto a neighbouring wrap decide whole plates) */
#define CLOSEUP_RIDGEGROW_ORD_DISC 2.0      /* ..over a disc of this radius across it (13 lattice points: porosity and specks average out) */
#define CLOSEUP_RIDGEGROW_ORD_OCC 0.30      /* a sheet: a profile maximum of at least this occupancy (4 of the 13 points) */
#define CLOSEUP_RIDGEGROW_ORD_VALLEY 0.60   /* two maxima whose valley stays above this x the lower are one sheet */
#define CLOSEUP_RIDGEGROW_ORD_SNAP 2.5      /* the cell's sheet: the peak nearest the step-consistent point, at most this far (vox) */
#define CLOSEUP_RIDGEGROW_ORD_MARGIN 2.0    /* ..and nearer than the next peak by this much, or the cell waits (ambiguous) */
#define CLOSEUP_RIDGEGROW_ORD_MARGIN_IN 0.5 /* ..the margin asked of a cell with placed cells on opposite sides (an interpolation) */
#define CLOSEUP_RIDGEGROW_ORD_WIDE 5.5      /* a peak wider than this at half height is fused layers: the cell waits */
#define CLOSEUP_RIDGEGROW_ORD_APPEAR 2.5    /* a sheet beside the cell this much nearer (vox) than any placed 4-neighbour had one
                                             * is two touching wraps parting: the cell waits.  A sheet converging at 45 degrees
                                             * comes 2 vox nearer per cell, so it is seen coming */
#define CLOSEUP_RIDGEGROW_ORD_APPEAR_NEAR 6.0   /* ..when it appears within this of the cell's own sheet (a branch leaving it); a
                                             * sheet a pitch away coming and going with gaps in its own band is not a parting */
#define CLOSEUP_RIDGEGROW_ORD_BAND 0        /* CANDIDATE, off (11-09, the 38 controls at scan 8: bands of 4 cells leave 100,028 cells
                                             * off, of 16 cells 113,398, best-first alone 45,320).  > 0: cells are placed in bands of
                                             * this many cells of canvas distance from the surface, best first within a band */
#define CLOSEUP_RIDGEGROW_ORD_RAMP 0.0      /* CANDIDATE, off (11-09: with 2.5 the 38 controls came out the same, 113,764 vs 113,737
                                             * cells off at scan 12; few cells have a sheet on both sides inside the scan).  > 0: the
                                             * cell's summed motion across the stack (vox, relative to the sheets on both sides) beyond
                                             * which its ridge is taken to run from one layer to the next: it waits */
#define CLOSEUP_RIDGEGROW_ORD_RAMP_KEEP 0.9 /* ..each placed neighbour's sum kept by this factor per cell (a memory of ~10 cells:
                                             * a step of a layer in under ~20 cells is caught, slow breathing of the stack is not) */

/* sheet_cut (2026-11-10; the user on the PHerc0358 line-135 bay fill: "a giant criss-cross jigsaw puzzle, which indicates
 * incorrect construction"): the ONE layer that continues a trusted sheet across a hole, as the minimum-cost surface
 * separating the voxels just above the sheet from those just below it (src/flatten/sheet_cut.{h,c}).  A surface through
 * pred_ridge's layer-centre band is cheap, through papyrus off the band dearer, across the dark gap between two layers
 * dearest, so it follows one layer and bridges that layer's own holes rather than stepping onto a neighbour.
 * REGIME-BOUND: the block sizes and costs were set on PHerc0358's crushed core (layers 4-10 vox apart, band 3 vox thick). */
#define SHEET_CUT_BLOCK_0 64            /* the first level, the whole box: the gap between layers is cut into pieces per block of
                                         * this side (vox) */
#define SHEET_CUT_BLOCK_1 16            /* the second level, in a shell round the first level's cut */
#define SHEET_CUT_BLOCK_2 4             /* the last level, in a shell round the second's */
#define SHEET_CUT_TINY_A 8              /* before the last level: a gap piece under this many voxels in its block counts as band
                                         * (the 1-voxel gaps of touching layers shatter into specks that only bloat the graph) */
#define SHEET_CUT_TINY_B 0              /* the last level: every gap voxel counts */
#define SHEET_CUT_COST_BAND 2           /* a voxel face through the band */
#define SHEET_CUT_COST_BRIGHT 4         /* a face between two off-band voxels as bright as papyrus (a hole in the layer's band:
                                         * the papyrus is there, its centre was not predicted) */
#define SHEET_CUT_COST_DARK 128         /* ..as dark as the gap between layers; linear in CT between the two (no threshold).
                                         * MEASURED 11-10 across the accepted PHerc0358 sheet (40,000 cells, two places): CT on the
                                         * sheet p25 110 / p50 133; the minimum in the gap to the next layer p50 47-53 where that
                                         * layer is 6-8 vox away, 64-81 at 4-5 vox, and no dip at all at 2-3 vox (touching layers) */
#define SHEET_CUT_CT_BRIGHT_PCT 25      /* the bright end of that ramp: this percentile of the CT over the band's own voxels (~100) */
#define SHEET_CUT_CT_DARK_PCT 10        /* the dark end: this percentile of the same (~55: band voxels that lie in a gap) */
#define SHEET_CUT_SHELL_BLOCKS 1        /* a shell: the blocks of the level before within this many blocks of its cut */
#define SHEET_CUT_PRESS_ROUNDS 4        /* a shell is widened where the level's cut presses on its rim, at most this often */
#define SHEET_CUT_SEED_NEAR 2.0         /* the trusted sheet seeds the voxels from this far (vox) along its normal, both ways.. */
#define SHEET_CUT_SEED_TAPER 0.10       /* ..to a depth of this x the canvas distance (px) to the sheet's nearest edge: a slab, not
                                         * a skin, and one that deepens away from the edges.  A skin of seeds lets the cut wrap them
                                         * (the sheet plus one layer under it, closed along the sheet's edges) for less than
                                         * spanning a large hole.  MEASURED 11-10 on the whole accepted PHerc0358 sheet: with the
                                         * slab capped at 32 vox the cut did exactly that, along a layer ~55 vox under the sheet,
                                         * and left the bay open.  Under a slab whose depth grows with the distance to the edge no
                                         * single layer clears it: a wrap has to step down a layer every pitch / taper voxels.
                                         * Near an edge the slab stays thin: what lies beyond the edge is not known, and may fold
                                         * back under the sheet */
#define SHEET_CUT_SEED_DEPTH 400.0      /* ..and at most this deep */
#define SHEET_CUT_SEED_CLOSE 32.0       /* an edge: cracks and holes of the sheet narrower than 2 x this (canvas px) are not */
#define SHEET_CUT_SEED_CLEAR 0.5        /* ..and no deeper than this x the way to another part of the sheet itself (a fold) */

/* sheet_lay (src/flatten/sheet_lay.{h,c}; cut_surface.{h,c}): the cut's surface laid into a canvas's empty cells at once
 * (2026-11-10; the cell-by-cell growth left fronts, and the user saw their seams as "a giant criss-cross jigsaw puzzle").
 * REGIME-BOUND: the block and the reaches are in voxels of a 9.4 um scan whose layers lie 4 to 10 voxels apart. */
#define SHEET_LAY_BLOCK 8               /* the mesh of the cut: one vertex per piece of the surface in a block this many voxels a
                                         * side (a fold's two limbs in one block stay two vertices) */
#define SHEET_LAY_ON_VOX 2.5            /* a face of the cut this near a known cell lies on the accepted sheet (the cut passes within
                                         * 2.5 vox of 99.6% of bc1467's measured vertices) */
#define SHEET_LAY_ON_SHARE 0.75         /* a patch is pinned to the canvas when this share of its faces does */
#define SHEET_LAY_SPREAD_PX 48.0        /* ...and their canvas positions keep within this of their mean (a patch is ~8-12 vox across;
                                         * farther apart, the sheet lies there twice on the canvas and pins nothing) */
#define SHEET_LAY_MOUTH_CELLS 32        /* an opening of the target onto the empty canvas at least this many cells long is closed:
                                         * the shortest way over the surface between the known cells at its ends is pinned to the
                                         * STRAIGHT canvas line between them (target cells beyond that line are left).  Measured
                                         * 2026-11-10 on PHerc0358 bc1467: pinned to the line of mouth cells instead (run lay1) the
                                         * bay's L-shaped mouth of 3,849 px took a way of 1,922 vox and the outer half of the bay
                                         * was laid at under half size */
#define SHEET_LAY_MOUTH_SHORE_CELLS 2   /* an opening ends where the target's border comes within this many cells of a known cell.
                                         * A target that takes the bays in runs round a lobe's tip (a digital line wobbles a cell
                                         * about the hull's corner), and the border's cells either side of the tip were ONE opening:
                                         * measured 2026-11-11 on PHerc0358 bc1467 with bays as targets (runs bayK, bayK11): an
                                         * opening of 5,237 cells along the sheet's whole right side and one of 2,622 cells from
                                         * the left lobe's tip to the bottom found "no way over the free surface between its ends"
                                         * and stayed open (round 2 laid 2.88 M cells where round 1 had laid 3.32 M), and one of
                                         * 2,654 cells was closed along a 5,527 px line through the sheet itself */
#define SHEET_LAY_MOUTH_RIM_PX 256.0    /* an opening's way starts and ends at the sheet's rim -- a patch pinned to the sheet with a
                                         * free patch beside it -- nearest each of its end cells and within this many canvas px,
                                         * and its line runs between those two patches' canvas places.  The known cell nearest an
                                         * end (the rule before) is on the canvas's edge of the sheet, not always on that rim:
                                         * where the canvas has more room than the papyrus (the line-135 bay's mouth: 2,782 px for
                                         * 1,922 voxels) the sheet's own papyrus lies beside it.  Measured 2026-11-11 (PHerc0358
                                         * bc1467, round 2 of run bayK11, candidate mouths_9d268d39): the bay's mouth found no way
                                         * over the free surface -- the search covered all of it, 167,017 patches, and stopped 62
                                         * voxels short of the far end's patch -- and 5 of 20 openings stayed open (703,538 target
                                         * cells left where round 1 had left 76,328).  Since the reach below: the floor of the reach
                                         * (the two rims together within twice this of the two ends) */
#define SHEET_LAY_MOUTH_RIM_REACH 0.0   /* OFF (measured, below).  Over 0: the two rims TOGETHER lie no farther from the opening's two
                                         * ends than this many times the distance between the ends.  The free papyrus of a bay
                                         * does not always come up to both tips of its mouth: measured 2026-11-11 on PHerc0358
                                         * 546d8c (line 134; run pilot2b, round 1, candidate bayfix_171a52d3) the bay between the
                                         * sheet's two upper lobes has its mouth of 3,807 px on the run box's top face; its free
                                         * surface, one piece of 361,218 patches, meets the sheet 8 px from the left tip and nowhere
                                         * within 256 px of the right one (a piece of 808 patches lies there), and the mouth stayed
                                         * open: the bay was left empty, the surface beyond it piled up on the shores, and 1.38 M of
                                         * 3.31 M laid cells were at steps outside the engine's gate.  In first rounds this left
                                         * 3 openings of 22 open there (6,422 px of mouth), 6 of 23 on 368814, 2 of 15 on 75e711
                                         * (one of 6,901 px), 4 of 22 on 22d803.  A fixed radius was a threshold of its own; the
                                         * reach grows with the opening.  MEASURED AT 1.0 AND TURNED OFF the same evening (the same
                                         * cuts and meshes, the whole recipe; run pilot2c against pilot2b): more openings close
                                         * (the mouth left open 8,123 -> 1,701 px on 546d8c, 4,699 -> 292 on 22d803, 7,594 -> 914 on
                                         * 368814) but the draft holds LESS laid papyrus on every one of five regions, by 3 to 14%
                                         * (546d8c 5.80 -> 5.42 M px, 22d803 12.18 -> 11.82, 0fded7 3.84 -> 3.31, 75e711 1.48 ->
                                         * 1.34, 368814 7.44 -> 6.79): the mouths it adds are pinned to ways whose lengths are off
                                         * (the way is a path over the patches' graph, not a geodesic), the fill behind them is
                                         * uneven, and the flat and outline rules take it out with its neighbours.  0: each rim
                                         * within SHEET_LAY_MOUTH_RIM_PX of its own end, exactly as before */
#define SHEET_LAY_MOUTH_WAY_MAX 2.0     /* an opening whose way over the surface is over this many times its canvas line, or under
                                         * 1 / it, is left open: the close-up engine's observation gate (CLOSEUP_OBS_MIN_SCALE ..
                                         * CLOSEUP_OBS_MAX_SCALE), outside which no flattening brings a line and its papyrus
                                         * together (the line-135 bay's mouth is laid at 0.69 x and flattens in rounds) */
#define SHEET_LAY_GUIDED 0              /* 1 (or a lay job's "lay": {"guided": true}): the guided lay.  The free patches of the cut
                                         * are solved toward the sheet's own direction field -- at every patch the two directions in
                                         * the scroll that the canvas's axes stand for, taken from the sheet's map at its rim and
                                         * carried out over the mesh patch by patch -- so that two neighbours lie as far apart on
                                         * the canvas as they lie in the scroll (a least-squares fit, the same matrix as the
                                         * harmonic solve with another right-hand side), and no opening's line is pinned.  The
                                         * harmonic solve asks each free patch to lie at its neighbours' mean: papyrus that hangs
                                         * on ONE shore with its outer edge free is drawn onto the shore (no cell is laid from
                                         * it), unless an opening's way happens to run along that edge; and the straight line an
                                         * opening is pinned to is right only where the papyrus spans the opening.  Guided, a flap
                                         * keeps its own width, and papyrus between two shores the canvas holds too far apart is
                                         * spread evenly between them, as before.
                                         * MEASURED 2026-11-11 (PHerc0358 546d8c, the north bay, round 8 of run l134n before the
                                         * lay's rules): 537,095 cells laid on 0.92 M vox^2 of distinct papyrus (0.43 x), steps p10
                                         * 0.16 / p50 0.69 / p90 1.75 of a cell, 53% outside the engine's gate, 17,623 cells left
                                         * after the rules; and on bc1467 about 0.45 M cells are laid and taken out again in every
                                         * round.  OFF until the A/B is measured (the champion rule) */
#define SHEET_LAY_GUIDE_UNDER 1          /* the guided lay leaves out the free patches the harmonic lay would put under the sheet,
                                         * turned over: the cut's closing.  The cut is the border of a slab seeded behind and
                                         * before the sheet; beyond the sheet's border it folds round the slab's edge and runs back
                                         * along other wraps, hanging on the sheet's whole outline.  A harmonic map puts that under
                                         * the sheet turned over (the recipe's lay lays nothing of it); developed outward from the
                                         * border it would be laid into the bays as the sheet's continuation.  MEASURED 2026-11-12,
                                         * PHerc0358, first rounds, cells 16 to 64 px beyond the sheet that face against it: 546d8c
                                         * 10.4% of the guided lay's without a rule, 3.4% of the recipe's; bc1467 0.6% and 0.5% */
#define SHEET_LAY_GUIDE_BEHIND 0         /* 1: the guided lay also does not develop a free patch when a patch already laid out lies
                                         * on the line along its normal within SHEET_LAY_GUIDE_BEHIND_VOX and faces against it.
                                         * OFF: it took the closing out (546d8c 10.4% -> 0.13%) and with it the sheet's own papyrus
                                         * beyond every fold that lies flat on itself: 939,778 of 3.70 M laid cells on bc1467 */
#define SHEET_LAY_GUIDE_BEHIND_VOX 400.0 /* the guided lay does not develop a free patch when a patch already laid out (the sheet's,
                                         * or free papyrus developed before it) lies on the line along its normal within this, either
                                         * way, and faces against it.  The cut is the border of a slab seeded up to 400 voxels behind
                                         * and before the sheet (sheet_cut's seed depth); beyond the sheet's border it folds round
                                         * the slab's edge and runs back along other wraps, its closing, which the lay would unfold
                                         * into the bays as the sheet's continuation.  MEASURED 2026-11-12, PHerc0358 546d8c, first
                                         * round, cells 16 to 64 px beyond the sheet: 10.4% of the guided lay's faced against the
                                         * sheet, 3.4% of the recipe's (the harmonic lay maps the closing under the sheet, turned
                                         * over, and lays nothing from it); bc1467 0.6% and 0.5% */
#define SHEET_LAY_GUIDE_TEAR 1.0         /* the guided lay tears where the canvas cannot hold the papyrus: a triangle's weight is
                                         * 1 / (1 + (misfit / this)^8), misfit = on its worst edge the difference between the step
                                         * the sheet's directions ask and the two patches' first places (each carried outward from
                                         * its own rim), over the papyrus between the two rims through the edge.  At this value a
                                         * misfit of half the papyrus (the canvas 1.5 x too wide, inside the close-up engine's gate
                                         * of 2) keeps 99.6% of the weight and is spread evenly; a misfit equal to the papyrus keeps
                                         * half; 1.5 times, 4%; from 2.4 times the triangle is left out.  MEASURED 2026-11-11, PHerc0358 546d8c and bc1467: both sheets run
                                         * about 1.7 and 1.5 times round the scroll, and where two turns lie against each other
                                         * the cut's free surface bridges between them, mesh neighbours whose canvas places lie
                                         * 4,300 to 5,300 px apart (18,606 of 1.15 M edges; 1,439 of 1.04 M); spread by least
                                         * squares those smeared 546d8c's free papyrus across the canvas (half the edges outside
                                         * 0.8 .. 1.25 of the step asked) */
#define SHEET_LAY_GUIDE_MARGIN_PX 64.0   /* the guided lay solves the free patches whose first place (carried outward from the
                                         * sheet's rim along its directions) lies within this of an open target cell.  The cut's
                                         * free surface runs on round the scroll's wrap and out to the run box; in one solve what
                                         * does not fit out there reaches into a bay as far as its mouth is wide */
#define SHEET_LAY_GUIDE_NORMAL_ROUNDS 3  /* the guided lay carries the sheet's directions over normals evened this many times over
                                         * the cut's mesh (each patch the mean of its own and its neighbours'): a patch's own
                                         * normal is the mean of a few dozen voxel faces, up to 30 degrees off the surface's */
#define SHEET_LAY_MOUTH_DEPTH 0         /* 1 (or a lay job's "lay": {"mouth_depth": true}): an opening's line follows the papyrus.  The
                                         * way over the free surface between an opening's two ends is pinned along the straight line
                                         * between them, and that is right where the papyrus spans the opening.  Where it does not --
                                         * a flap along the bay's shores whose outer edge the way follows -- the line lies far out
                                         * over empty canvas, and the flap is fanned out from the shore to it.  With this on, each
                                         * point of the way is pinned no farther from the sheet than the papyrus is.  Its depth
                                         * against the line: s = its distance over the free surface from the nearest patch of the
                                         * sheet (divided by the way's own length per px of its line, so that a way that spans its
                                         * opening has s = 1) over the canvas distance from that patch to the point's place on the
                                         * line.  Under 1 the point is drawn toward its own place by the sheet's map continued from
                                         * that patch (lay_rim_frame), by 1 - s^4 of the way.  Continuous in the depth: a way as
                                         * deep as its line is where it was.  The selftest's flap along two shores lies 56 vox from
                                         * its true place at p95 on the straight line, 13 with the point put at its depth along the
                                         * direction to its place on the line (the first form), 7 by 1 - s^2 and 3 by 1 - s^4 (this).
                                         * MEASURED 2026-11-11 (PHerc0358 bc1467, run bayK11, six rounds): the notch at the sheet's
                                         * upper right holds 0.5 M vox^2 of papyrus; its opening is 3,616 px long and its way 3,493
                                         * vox (0.97 x: inside the way's bound), yet the papyrus behind it is laid at 0.64 x the
                                         * canvas it covers (steps p50 0.73, p10 0.55 of a cell), in streaks; the engine's gate
                                         * refuses 301,865 of the fill's nodes there, and 8 to 22% of that papyrus reaches the
                                         * lattice in any round (21.8% the draft).  OFF until the A/B is measured (the champion rule) */
#define SHEET_LAY_CONFORMAL 0           /* 1: the free border of the cut's mesh takes the conformal energy's natural condition (the
                                         * surface runs on past an opening).  OFF, measured 2026-11-10 (run lay3, no pinned ways):
                                         * every interior hole was laid well, but toward the bay's mouth, where the two shores do
                                         * not fit, the scale ran away -- 71,942 triangles over 8 x their own size and 971,215 of
                                         * 2,925,653 target cells left */
#define SHEET_LAY_THIN 0.05             /* a triangle laid at under this share of its own area lays no cell (the surface beyond an
                                         * opening piles up on the opening's line) */
#define SHEET_LAY_FAT 8.0               /* ...nor a triangle laid at over this many times its own area (the free surface beyond the
                                         * sheet's edge is laid at any size: run lay2's bay was laid from a few such triangles) */
#define SHEET_LAY_TURNED 0              /* 1: a cell that only a turned-over triangle reaches (the map folds there) is laid from it; 0:
                                         * it is left (and closed with its hole, or stays empty).  Measured 2026-11-10 (PHerc0358 bc1467,
                                         * round g5f, laid on): 7,997 such cells, most of them one stripe laid straight across the hole
                                         * at the scroll's core, the rest in the folds of the pinched spot above the bay */
#define SHEET_LAY_CLOSE_EXCESS 0.001    /* with "closing": a closed hole whose membrane holds more or less surface than its canvas by over
                                         * this share of the sheet's cells is reopened whole; the others stay closed, stretched or not, and
                                         * the flattening that follows fits the canvas to them.  Measured 2026-11-10 (PHerc0358 bc1467, 5.9 M cells):
                                         * the two parts of the core hole hold 1.91% and 1.84% of the sheet more than their canvas, the
                                         * other 620 closed holes at most 0.0104%; with the core closed the engine's SLIM bends the sheet
                                         * (accepted papyrus off by over 10% at 16 px: 2.9% -> 11.5%).  A rule on the membrane's steps
                                         * (over 1.5 cells on a tenth of them) also reopened 88 small holes; dropped */
#define SHEET_LAY_SNAP_VOX 12.0         /* a closing's membrane cell is moved onto the cut's surface when the cut lies within this of it
                                         * (SheetLay_snap).  Measured 2026-11-10 (PHerc0358 bc1467, the pinched spot at the bay's rim, round
                                         * g4h): the membrane's cells lie 1.0 voxels off the cut's layer at the median, 4.0 at the 90th
                                         * percentile, 8.4 at most; layers are 4-10 voxels apart, and the cut is one surface, so the
                                         * nearest crossing along the membrane's normal is the layer the membrane spans */
#define SHEET_LAY_AGAIN 0               /* 1: with "closing", the leftovers are laid again with every cell laid so far as a pin
                                         * (crg_lay_again).  Measured dead 2026-11-10 (PHerc0358 bc1467, run dbg7): it laid 39,765 of
                                         * 61,187 cells, and the pairs of neighbours over three cells apart went 18,579 -> 18,289, those
                                         * under a third 8,030 -> 11,743: the cut has a pocket at the pinched spot, and any map of it is
                                         * a jumble */
#define SHEET_LAY_JUMP_RATIO 2.0        /* with "closing": a laid cell whose step to a neighbour is over this many cells of 3-D length,
                                         * or under 1 / this of a cell, is taken out before the closing (crg_release_jumps), and a cell
                                         * of SheetLay_snap at such a step is the membrane again (crg_snap_keep_regular).  The close-up
                                         * engine's observation gate (CLOSEUP_OBS_MIN_SCALE .. CLOSEUP_OBS_MAX_SCALE): it derives nothing
                                         * from a face scaled outside it.  Measured 2026-11-10 (PHerc0358 bc1467): at the pinched spot
                                         * 3,851 of 45,834 faces lay outside the gate, and a draft whose completion admits no loose
                                         * charts had two holes there (3,448 + 2,293 px) that its export could not bridge (islands).
                                         * With 3.0 (the engine's tear ratio) and the snap's cells kept as they came, rounds f6 and f7
                                         * got worse with every flattening pass (the fill's area over 25% off 1.09% -> 1.87% in two) */
#define SHEET_LAY_CGRID_MEMBRANES 0     /* --cgrid: 0 leaves FILL nodes (membranes) out of the lattice the engine flattens, 1 keeps them.
                                         * A membrane carries no papyrus, but its faces pull in the flattening like papyrus: over a tear
                                         * it holds the two sides apart at their 3-D distance, over a pocket's mouth it draws the sheet
                                         * together.  Measured 2026-11-10 (PHerc0358 bc1467, the same lay, round f8; share of area over
                                         * 10% / 25% off at 16 px): kept, accepted 2.11 / 0.20% and fill 8.04 / 0.49% after one call of
                                         * the engine's SLIM, 2.01 / 0.16 and 7.50 / 0.46 after two, and the accepted papyrus worse from
                                         * the third on (0.33% over 25%); left out, 1.78 / 0.14 and 7.15 / 0.38, then 1.70 / 0.12 and
                                         * 6.88 / 0.37, then 1.69 / 0.10 and 6.76 / 0.38 */
#define SHEET_LAY_ACCEPTED_VOX 1.5      /* "accepted_reference": an accepted vertex of the incoming surface farther than this from every
                                         * measured face of the accepted close-up's own surface is not accepted papyrus (crg_ref_on).
                                         * Measured 2026-11-10 (PHerc0358 bc1467): resampled accepted vertices lie 0.03 voxels from that
                                         * surface at the median and 0.41 at the 99th percentile; the vertices a lattice step had thrown
                                         * off lay 3 to 4,200 voxels from it */
#define SHEET_LAY_CGRID_GATE_ACCEPTED 1 /* --cgrid's gate also where three ACCEPTED nodes form a triangle the engine's gate would refuse:
                                         * two parts of the accepted close-up that abut on the lattice at a jump are FILL nodes there, so
                                         * the engine fills the place and joins them.  Measured 2026-11-10 (PHerc0358 bc1467 on its own
                                         * points, round q7): 2,566 such pairs at 4,051 nodes; without it draft 4f886b had 3 enclosed
                                         * holes (1,708 px) and 12 pieces beside the sheet (7,733 px) */
#define SHEET_LAY_OVER_VOX 0.25         /* the accepted papyrus keeps its own points (crg_lay_reanchor, crg_reanchor_nodes): a cell is on
                                         * the accepted surface only where it lies OVER a measured face of it, the part of its offset
                                         * along the face at most this.  Measured 2026-11-10 (rounds p1..p3, by distance alone): every
                                         * cell in a 1.5 voxel halo beside the accepted papyrus was piled onto its border's edge, 220,894
                                         * uneven pairs against 78,887, the fill's area over 10% off 2.35% -> 2.94% -> 3.34% */
#define SHEET_LAY_LEVEL_CELLS 4         /* "flat" (the last lay round): the sheet's step is taken on the plane fitted to the measured cells
                                         * within +-this many cells (crg_level_point): 16 px, the scale the flattening is judged at; a voxel
                                         * surface's terraces (2.4% of the nodes step over 1.25 cells) are not what is asked */
#define SHEET_LAY_FLAT_RATIO 1.25       /* ... and a laid cell at a step over this many cells, or under 1 / it, is taken out where the sheet
                                         * encloses it (crg_release_uneven).  Measured 2026-11-10 (PHerc0358 bc1467, round f12; the engine's
                                         * SLIM converged): with those cells out of the lattice the SAME coarse triangles lie twice as flat
                                         * (fill over 10% off 3.27% -> 1.57%, accepted 0.72% -> 0.30%, nothing over 25%; 1.2% of the nodes);
                                         * at 1.4: 4.32% -> 3.29% (0.4% of the nodes).  Not the engine's gate (2): the cells between 1.25 and 2
                                         * round a pocket are what holds the far field */
#define SHEET_LAY_CGRID_GATE 1          /* --cgrid: a node of the fill at a lattice triangle the engine's gate would refuse, or cut off
                                         * from the accepted surface, is a FILL node (crg_cgrid_gate) */
#define SHEET_LAY_REACH_VOX 4.0         /* a laid cell takes the measured surface's point on its normal within this */
#define SHEET_LAY_NEAR_VOX 3.0          /* ...or, failing that, the measured surface's nearest point within this (charts end at
                                         * cube faces); with neither the cell is a membrane */
/* WHICH measured face a laid cell takes (2026-11-18, the goal "fix grown material in the close-up engine").  Until then
 * each cell took, on its own, the NEAREST face on its normal within SHEET_LAY_REACH_VOX.  Measured on the laid patches of
 * PHerc0358 candidates 1 and 2 against their source charts (D:/vesuvius/experiments/2026-11-17_pherc0358_foldovers, REPORT
 * section 8): relief within 16 nodes p50 2.0-2.3 vox against 0.76, over 5 vox on 12-14% against 2.3%; 23-28% of the patch
 * cuts the CT's layers at over 20 degrees against 5-6.5%; in section the surface leaves its layer for a neighbouring
 * chart for a few tens of nodes and comes back (9 vox for 40 nodes: the "foldovers" seen in a viewer).  Where the sheet's
 * own chart is missing and another surface lies within reach, the nearest-face rule goes to that surface.
 * With SHEET_LAY_CONTINUITY the face is chosen ALONG the sheet (sheet_lay.c lay_continuity): the cells beside the
 * accepted sheet take the face that continues the sheet's own offset from the cut, a neighbour takes the face within
 * SHEET_LAY_LINK_VOX of a taken one, and what that does not reach is started from the smooth field of the offsets found
 * so far -- first within SHEET_LAY_SEED_VOX of it, in SHEET_LAY_CONT_ROUNDS steps up to SHEET_LAY_LINK_VOX.  A cell with
 * no such face is laid at the field's offset as a membrane (no measured papyrus), never on another surface. */
#define SHEET_LAY_CONTINUITY 1          /* 0 (or a lay job's "lay": {"continuity": false}): the nearest face per cell, as before */
#define SHEET_LAY_LINK_VOX 2.5          /* a neighbour's face within this of a taken one is the same sheet going on.  Under half
                                         * the least distance between two surfaces of a chart pool along a normal (MEASURED
                                         * on candidate 1's pool: 6.2 vox at the 10th percentile, 9.5 at the median; a second
                                         * surface within 8 vox on 0.01-0.03% of nodes), over the steps between two chart
                                         * pieces of one layer (1-3 vox) */
#define SHEET_LAY_SEED_VOX 1.0          /* a face this near the offsets' field starts a new stretch (the first round) */
#define SHEET_LAY_CONT_ROUNDS 4         /* rounds of starting from the field, the tolerance going from SEED to LINK */
#define SHEET_LAY_CONT_NARROW_CELLS 4   /* the field: three box passes of this half-width (a Gaussian of about 4.5 cells) ... */
#define SHEET_LAY_CONT_WIDE_CELLS 32    /* ... handing over to this wider one, then to the median offset, where it holds few
                                         * or no offsets */
#define SHEET_LAY_CONT_PRIOR_W 0.05     /* the share of a full window at which the wider scale counts as much as the narrow one */
#define SHEET_LAY_CONT_REACH_VOX 8.0    /* continuity: the measured faces are looked for this far along the cut's normal (the
                                         * nearest-face rule: SHEET_LAY_REACH_VOX).  Continuity, not nearness to the cut, picks
                                         * among them, so the sheet can be followed where the cut drifts off it by more than
                                         * the old reach (the cut is a minimum cut through the prediction's band; it may run
                                         * along a neighbouring layer for a stretch) */
#define SHEET_LAY_SEAT_RAMP_VOX 16.0    /* SheetLay_seat: a laid cell's seat on the CT rises continuously from none at the
                                         * accepted sheet to all of it this far from it (one sheet-scale sigma of the seat's
                                         * field, TXS_SIGMA_PX): no step at the patch's rim */
#define SHEET_LAY_CONT_STEP_CELLS 3.0   /* continuity: a neighbour's face more than this many cells (+ the link) from the taken
                                         * one in 3-D is not the sheet going on (a ray along a wall of the cut meets a face far
                                         * off to the side) */

#endif
