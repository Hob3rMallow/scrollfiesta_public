#ifndef REGION_PRIORS_INCLUDED
#define REGION_PRIORS_INCLUDED

/* ============================================================================
 * region_priors.h -- a region job's meshing priors in C (2026-10-28):
 * scripts/first_letters/region_job.py umbilicus() (its per-slab fits) and
 * pitch() (its wrap spacings), behind `grid_carve --umbilicus-rows` and
 * `grid_carve --pitch`.  region_job keeps the bookkeeping around them (the
 * median-3 + quadratic axis, axis.csv, umbilicus.json, pitch.json, the review
 * PNG); the tool computes what the Python computed, in the Python's order:
 *
 * umbilicus rows: per 128-slab of the box, the mean of 8 L0 RAW slices about
 *   the slab's centre (only those slices are read: the Python read whole 2 MB
 *   chunks for them), 2 x 2 means, the structure tensor (scipy gaussian_filter
 *   sigma 1 then 4, reflect, its symmetric correlation order; np.gradient;
 *   numpy's float32 arithmetic, its SIMD float32 cos / sin, atan2f), the
 *   threshold max(20, 0.35 x the 60th percentile of the slab's positives,
 *   numpy's float32 lerp), then the IRLS point closest to the normal lines
 *   (Tukey weights, numpy's pairwise sums) in windows 720 and 520 vox about
 *   the running estimate from the job's seed.  Everything up to the 2 x 2
 *   solves is the Python's bit for bit; numpy's eigvalsh / solve (LAPACK) are
 *   not mirrored, so the centres agree to rounding (~1e-12 vox), not bit for
 *   bit (the A/B's tolerance).
 * pitch: every other axis row's slice of the F0 prediction cubes, 96 rays of
 *   radii 80..640 step 0.5 from the axis (rint half-even), foreground-run
 *   starts, their spacings in (3, 80), numpy's linear percentiles -- exact.
 *
 * Jobs (written by region_job.py; constants REGION_PRIORS_* in
 * pipeline_constants.h):
 *   {"schema": "region-umbilicus-job-v1", "raw": <RAW array dir "0">,
 *    "context_yx": [y0, y1, x0, x1], "box_z": [z0, z1], "seed_yx": [y, x]}
 *   -> {"rows": [{"z", "y", "x", "n", "cond"}, ...]}
 *   {"schema": "region-pitch-job-v1", "pred": <cubes_PRED dir>,
 *    "box": [z0, z1, y0, y1, x0, x1], "axis": [[z, y, x], ...] (the rows used)}
 *   -> {"samples": n, "p10", "p25", "p50", "p75"} (the percentiles when
 *      samples >= REGION_PRIORS_PITCH_MIN_SAMPLES)
 * ==========================================================================*/

/* Write the job's result JSON to out_path.  0, or 1 with a message on stderr (the tool's exit code). */
int RegionPriors_umbilicus(const char *job_path, const char *out_path);
int RegionPriors_pitch(const char *job_path, const char *out_path);

/* numpy's float32 cos / sin (its SIMD Cody-Waite reduction and polynomials with fused multiply-adds; the CRT's
 * cosf / sinf past the reduction's range).  grid_carve --np-trig <in.f32> <out.f32>: out = cos(x), sin(x) pairs. */
float RegionPriors_np_cosf(float x);
float RegionPriors_np_sinf(float x);
int RegionPriors_trig_file(const char *in_path, const char *out_path);

int RegionPriors_selftest(void);

#endif
