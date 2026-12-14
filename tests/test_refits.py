import unittest
from unittest.mock import patch

import numpy as np

from run_gap_refits import contrasts, fit_draw, original_folds, resample_in_folds


class JointRefitTests(unittest.TestCase):
    def test_duplicates_stay_inside_their_original_fold(self):
        fold = np.repeat(np.arange(5), 18)
        sampled = resample_in_folds(fold, np.random.default_rng(42))
        np.testing.assert_array_equal(fold[sampled], fold)
        self.assertLess(len(np.unique(sampled)), len(sampled))

    def test_all_sources_and_learners_use_the_same_training_participants(self):
        config = {'n_splits': 5, 'primary_seed': 42, 'learners': ['ridge_logit', 'boosting']}
        trainee_y = np.arange(25, dtype=float)
        control_y = np.zeros(27)
        arrays, folds = {}, {}
        for source, n_controls in [('CPS1', 60), ('PSID1', 75)]:
            d = np.r_[np.ones(len(trainee_y)), np.zeros(n_controls)]
            y = np.r_[trainee_y, np.zeros(n_controls)]
            arrays[source] = (y[:, None], y, d)
            folds[source] = original_folds(d, config)

        sampled = []

        def holdout(x, y, d, outcome, propensity, n_splits, seed):
            sampled.append(y[d == 1].copy())
            return np.zeros_like(y), np.full(len(y), .25), original_folds(d, config), []

        with patch('run_gap_refits.crossfit', side_effect=holdout), patch('run_gap_refits.models', return_value=(None, None)):
            effects = fit_draw((config, trainee_y, control_y, arrays, folds), 3)
        self.assertEqual(len(sampled), 4)
        self.assertLess(len(np.unique(sampled[0])), len(trainee_y))
        for draw in sampled:
            np.testing.assert_array_equal(draw, sampled[0])
        for estimate in effects.values():
            self.assertAlmostEqual(estimate, sampled[0].mean())
        for learner in config['learners']:
            np.testing.assert_allclose(list(contrasts(effects, learner).values()), 0, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
