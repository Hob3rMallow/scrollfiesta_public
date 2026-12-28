"""Two-sided profile tracking on known, masked and contradictory data."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import trace_seam_ct as trace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import selftest_scratch as st


class TestProfiles(unittest.TestCase):
    def test_stationary_and_bending(self):
        x = np.arange(-14, 15)
        for peak in [np.zeros(17), 2 * np.sin(np.linspace(0, np.pi, 17))]:
            data = 40 + 132 * np.exp(-(((x - peak[:, None]) / 2) ** 2))
            result = trace.track(data)
            self.assertEqual(result['result'], 'consistent')
            self.assertEqual(result['from_low']['offset'], result['from_high']['offset'])

    def test_opposite_layers(self):
        x = np.arange(-14, 15)
        side = np.exp(-(((x - 4) / 1.4) ** 2))
        data = np.stack(
            [35 + 150 * (side * min(1, t / 8) + side[::-1] * min(1, (16 - t) / 8)) for t in range(17)]
        )
        self.assertNotEqual(trace.track(data)['result'], 'consistent')

    def test_no_credit_for_blanks(self):
        blank = np.ones((17, 29)) * 20.0
        self.assertEqual(trace.track(blank)['result'], 'flat shoulder')
        blank[1, 10] = 0.0
        self.assertEqual(trace.track(blank)['result'], 'missing data')
        blank[1, 10] = np.nan
        self.assertEqual(trace.track(blank)['result'], 'missing data')

    def test_never_interpolate_absent_chunk(self):
        with st.scratch('ct_stencil') as root:
            (root / '.zarray').write_text(
                json.dumps({'chunks': [128] * 3, 'dtype': '|u1', 'order': 'C', 'compressor': None})
            )
            (root / '0/0').mkdir(parents=True)
            data = np.full((128,) * 3, 100, 'u1')
            data[0, 0, 0] = 0
            raw = data.tobytes()
            (root / '0/0/0').write_bytes(raw)
            scan = trace.Scan(root, {'raw/0/0/0': trace.sha(raw)})
            result = scan.sample(np.array([[1, 1, 127.0], [1, 1, 127.001], [0, 0, 0.5], [0, 0, 1.0]]))
            np.testing.assert_allclose(result, [100.0, np.nan, np.nan, 100.0])
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                trace.Scan(root, {'raw/0/0/0': 'bad'}).chunk(0, 0, 0)


if __name__ == '__main__':
    unittest.main()
