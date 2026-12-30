"""closeup_fibers.completion_window and completion_job: when a completion is kept inside its own window of a sheet."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'scripts/first_letters'), str(ROOT / 'scripts/ink')]
import closeup_fibers as F


class Window(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.review = self.root / 'review'
        (self.review / 'closeup_context').mkdir(parents=True)
        (self.root / 'engine').mkdir()
        for name in (F.WINDOW_PIECES, F.WINDOW_SIGNS[0]):
            (self.review / name).write_text('chart,window\n')
        self.engine([F.WINDOW_CAPABILITY])
        self.frozen = dict(tools=dict(fiber_closeup=dict(path=str(self.root / 'engine/ink_closeup.exe'), sha256='ab')))
        self.config = dict(layout=str(self.review / 'closeup_context'), raw='r', axis='a', voxel_um=9.596,
                           z_top_to_bottom=True)

    def engine(self, capabilities, sha='ab'):
        (self.root / 'engine/manifest.json').write_text(json.dumps(dict(sha256=sha, capabilities=capabilities)))

    def ask(self, *layouts, **config):
        return F.completion_window(self.frozen, dict(self.config, **config),
                                   dict(sources=[dict(layout=str(p)) for p in layouts]))

    def test_pool_is_the_review_or_its_context(self):
        for pool in (self.review, self.review / 'closeup_context'):
            self.assertEqual(self.ask(self.root / 'elsewhere', pool),
                             dict(review=str(self.review.resolve()), pool=str(pool)))

    def test_off(self):
        self.assertIsNone(self.ask(self.review, adopt_window=False))
        self.assertIsNone(self.ask(self.root / 'elsewhere'))
        self.engine([])
        self.assertIsNone(self.ask(self.review))
        self.engine([F.WINDOW_CAPABILITY], 'cd')      # a manifest of another binary
        self.assertIsNone(self.ask(self.review))

    def test_which_sheets(self):
        (self.review / F.WINDOW_SIGNS[0]).unlink()     # a sheet in one piece: only on request
        self.assertIsNone(self.ask(self.review))
        self.assertIsNotNone(self.ask(self.review, adopt_window=True))
        (self.review / F.WINDOW_SIGNS[1]).write_text('{}')      # joined from windows
        self.assertIsNotNone(self.ask(self.review))
        (self.review / F.WINDOW_PIECES).unlink()
        self.assertIsNone(self.ask(self.review, adopt_window=True))

    def test_job(self):
        args = (Path('b'), 's', 'src', 6, .01, self.config, dict(seed_box=[0, 0, 1, 1], operation='align-closeup'),
                Path('f'), 'cu')
        plain = F.completion_job(*args)
        limited = F.completion_job(*args, window=dict(review='r', pool='p'))
        self.assertNotIn('adopt_window', plain['pass_config'])
        self.assertEqual(limited['pass_config'].pop('adopt_window'), dict(review='r', pool='p'))
        self.assertEqual(plain, limited)


if __name__ == '__main__':
    unittest.main()
