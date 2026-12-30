"""Tests for decisions which must stay independent of the provisional scan."""
import unittest

import numpy as np

import closeup_ownership as ownership


class TestOwnership(unittest.TestCase):
    def test_evidence_can_move_an_old_piece(self):
        offer = dict(score=.95, delta=67, witnesses=12, found=40, held=15,
                     ct=.82, win=.9, tangent=.96, span=90, footprint=2700,
                     fibre=dict(n=11, old=.75, candidate=.93))
        inputs = dict(prior_agreement=.8, best_prior_fit=.1, area=7000,
                      displacement=2, contacts=8)
        self.assertTrue(ownership.transfer_score(offer, **inputs).accept)
        # The same candidate loses if its putative join disagrees with the
        # underlying field, even though every geometric score is unchanged.
        offer['fibre']['candidate'] = .3
        self.assertFalse(ownership.transfer_score(offer, **inputs).accept)
        offer['fibre']['candidate'] = .93
        offer['held'] = 1
        self.assertFalse(ownership.transfer_score(offer, **inputs).accept)

    def test_previous_placement_can_win(self):
        proposal = dict(score=.80, delta=90, witnesses=12, found=20, held=10,
                        ct=.83, win=.81, tangent=.97, span=110, footprint=950,
                        fibre=dict(n=10, old=1., candidate=.75))
        decision = ownership.transfer_score(
            proposal, prior_agreement=1., best_prior_fit=.96, area=5000,
            displacement=1, contacts=12)
        self.assertGreater(decision.incumbent, decision.challenger)
        self.assertFalse(decision.accept)

    def test_registration_competition(self):
        p = dict(score=.91, footprint=1000)
        scorer = ownership.registration_score
        baseline = scorer(p, available=.7, matched=.4, source_size=3000, agreement=0)
        better = scorer(p, available=.7, matched=.4, source_size=3000, agreement=2)
        occluded = scorer(p, available=.02, matched=.4, source_size=3000, agreement=2)
        self.assertLess(occluded, baseline)
        self.assertLess(baseline, better)

    def test_bijective_transfer_and_bounds(self):
        source = np.zeros((32, 12), bool)
        source[4:6, 6] = True
        cells = np.array([[4, 6, 10, 9], [5, 6, 11, 9]])
        ownership.validate_transfer(cells, source, ~source)
        for second in [[4, 6, 11, 9], [5, 6, 10, 9], [5, 6, 4, 6],
                       [6, 6, 12, 9], [5, 6, 32, 10], [5, 6, 1, -1]]:
            with self.subTest(cell=second), self.assertRaises(ValueError):
                ownership.validate_transfer(np.array([cells[0], second]), source, ~source)

    def test_invalid_owners_fail_before_loading_native_code(self):
        a = np.zeros(1, ownership.SITE)
        a['id'] = -1
        with self.assertRaisesRegex(ValueError, 'rank'):
            ownership.resolve(None, [0, 0, 0, 1, 1, 1], a, [1], [1])


if __name__ == '__main__':
    unittest.main()
