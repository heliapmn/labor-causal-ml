import unittest

import numpy as np
import pandas as pd

from run_untreated_random import keep_random_controls, summarize


class RandomDeletionTests(unittest.TestCase):
    def test_draw_keeps_every_target_and_drops_ten_distinct_survey_people(self):
        member = np.tile([0, 0, 1], 40)
        keep = keep_random_controls(member, 'CPS1', 17)
        np.testing.assert_array_equal(keep, keep_random_controls(member, 'CPS1', 17))
        self.assertTrue(keep[member == 1].all())
        self.assertEqual((~keep).sum(), 10)
        self.assertFalse(np.array_equal(keep, keep_random_controls(member, 'CPS1', 18)))

    def test_comparison_counts_movements_in_either_direction(self):
        rows = pd.DataFrame({'sample': ['PSID1'] * 4, 'learner': ['boosting'] * 4,
                             'change_from_original': [-8, -1, 2, 6]})
        targeted = pd.DataFrame({'sample': ['PSID1'], 'learner': ['boosting'],
                                 'change_from_original': [-6]}).set_index(['sample', 'learner'])
        summary = summarize(rows, targeted).iloc[0]
        self.assertEqual(summary.random_as_large_as_targeted, 2)
        self.assertEqual(summary.median_random_abs_change, 4)
