"""Analysis-only local geometry gates for close-up signal preservation.

Absolute distortion and paired regression have different denominators. Never
subtract the strip's sampled bad share from the whole grown canvas's bad share.
"""
import numpy as np

LIMIT = 1.10
RELATIVE_TOL = 0.03
MAX_BAD_SHARE = 0.05
TILE_PX = 256
MIN_SAMPLES = 64


class Distortion:
    """Accumulate cell measurements across bounded-memory canvas tiles."""
    def __init__(self, paired=False):
        self.paired = paired
        self.n = self.bad = self.invalid = 0
        self.tiles = {}

    def add(self, s1, s2, rows, cols, reference=None):
        s1, s2, rows, cols = map(np.asarray, (s1, s2, rows, cols))
        valid = np.isfinite(s1) & np.isfinite(s2) & (s2 > 0)
        bad = (s1 > LIMIT) | (s2 < 1 / LIMIT)
        if self.paired:
            if reference is None:
                raise ValueError('Paired distortion requires the same source samples')
            a, b = map(np.asarray, reference)
            valid &= np.isfinite(a) & np.isfinite(b) & (b > 0)
            bad = ((s1 > LIMIT) & (s1 > a * (1 + RELATIVE_TOL))) | \
                  ((s2 < 1 / LIMIT) & (s2 < b / (1 + RELATIVE_TOL)))
        self.invalid += int((~valid).sum())
        rows, cols, bad = rows[valid], cols[valid], bad[valid]
        self.n += len(bad)
        self.bad += int(bad.sum())
        packed = ((rows // TILE_PX).astype(np.uint64) << np.uint64(32)) | (cols // TILE_PX).astype(np.uint64)
        keys, inv, counts = np.unique(packed, return_inverse=True, return_counts=True)
        counts_bad = np.bincount(inv, weights=bad, minlength=len(keys))
        for key, count, count_bad in zip(keys, counts, counts_bad):
            tile = self.tiles.setdefault((int(key) >> 32, int(key) & 0xffffffff), [0, 0])
            tile[0] += int(count)
            tile[1] += int(count_bad)

    def report(self):
        failed = [dict(row=r*TILE_PX, col=c*TILE_PX, samples=n, bad=b, share=b/n)
                  for (r, c), (n, b) in sorted(self.tiles.items())
                  if n >= MIN_SAMPLES and b / n > MAX_BAD_SHARE]
        return dict(samples=self.n, bad=self.bad, invalid=self.invalid,
                    bad_share=self.bad / self.n if self.n else None,
                    measured=self.n >= MIN_SAMPLES,
                    failed=bool(self.invalid or failed or
                                (self.n >= MIN_SAMPLES and self.bad / self.n > MAX_BAD_SHARE)),
                    failing_tiles=len(failed), worst_tiles=sorted(failed, key=lambda t: -t['share'])[:20],
                    paired=self.paired, limit=LIMIT, relative_tolerance=RELATIVE_TOL,
                    max_bad_share=MAX_BAD_SHARE, tile_px=TILE_PX, min_samples=MIN_SAMPLES)


def gate(absolute, paired, repair=False):
    """Repairs may retain old distortion, but may never introduce new distortion."""
    problems, retained = [], []
    for label, report, dest in [('close-up local distortion', absolute, retained if repair else problems),
                                ('paired source geometry regression', paired, problems)]:
        if not report['measured']:
            problems.append(f'{label}: unmeasured (only {report["samples"]} usable samples; {MIN_SAMPLES} required)')
        elif report['failed']:
            dest.append(f'{label}: {report["bad"]}/{report["samples"]} cells exceed the local 10% scale bound; '
                        f'{report["failing_tiles"]} tiles fail, {report["invalid"]} invalid cells '
                        f'(at most {MAX_BAD_SHARE:.0%} bad globally or per {TILE_PX}px tile)')
    return problems, retained
