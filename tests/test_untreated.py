import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor

import run_untreated as untreated
from labor_causal_ml.estimators import crossfit


class UntreatedComparisonTests(unittest.TestCase):
    def test_survey_membership_preserves_real_zero_treatment(self):
        nsw = pd.DataFrame({'treat': [1, 0, 0, 1], 're78': [900, 12, 14, 800]})
        cps = pd.DataFrame({'treat': [0, 0], 're78': [21, 22]})
        psid = pd.DataFrame({'treat': [0, 0, 0], 're78': [31, 32, 33]})
        raw = {'nsw_mixtape': (nsw, {}), 'cps_mixtape': (cps, {})}
        with patch.object(untreated, 'load_source', side_effect=raw.__getitem__), patch.object(
            untreated, 'load_psid', return_value=(psid, {})
        ):
            frames, _, _ = untreated.assemble_samples()
        for source, controls in [('CPS1', cps), ('PSID1', psid)]:
            frame = frames[source]
            self.assertTrue(frame.treat.eq(0).all())
            np.testing.assert_array_equal(frame.loc[frame.nsw_control == 1, 're78'], [12, 14])
            np.testing.assert_array_equal(frame.loc[frame.nsw_control == 0, 're78'], controls.re78)

    def test_stratified_interval_uses_within_source_variation(self):
        member = np.array([1, 1, 0, 0, 0])
        m = np.array([1., 9., 7., 8., 4.])
        y = m + [2., 6., 1., 4., 0.]
        e = np.array([.4, .7, .5, 2 / 3, 1 / 3])
        result = untreated.stratified_estimate(y, member, m, e)
        # NSW residuals are 2, 6. Survey odds-weighted residuals are 1, 8, 0.
        self.assertAlmostEqual(result['estimate'], 4 - 9 / 2)
        self.assertAlmostEqual(result['standard_error']**2, 8 / 2 + 3 * 19 / 4)

    def test_survey_ranking_resolves_ties_in_original_row_order(self):
        member = np.array([1, 0, 0, 1, 0, 0])
        scores = np.array([.99, .70, .45, .90, .70, .50])
        ranked = untreated.rank_survey_controls(member, scores)
        np.testing.assert_array_equal(ranked, [1, 4, 5, 2])

    def test_refitting_preserves_held_out_people_after_deletion(self):
        member = np.tile([1, 0], 9)
        x = np.arange(len(member), dtype=float).reshape(-1, 1)
        y = x[:, 0]**2
        _, _, folds, _ = crossfit(x, y, member, DummyRegressor(), DummyClassifier(), 3, 13)
        keep = np.ones(len(member), dtype=bool)
        keep[[1, 7]] = False
        original_folds = folds[keep]
        m, e, assigned, _ = crossfit(
            x[keep], y[keep], member[keep], DummyRegressor(), DummyClassifier(),
            3, 999, fold_ids=original_folds,
        )
        np.testing.assert_array_equal(assigned, original_folds)
        for fold in range(3):
            held_out = original_folds == fold
            training = keep & (folds != fold)
            np.testing.assert_allclose(m[held_out], y[training & (member == 0)].mean())
            np.testing.assert_allclose(e[held_out], member[training].mean())

    def test_refit_rejects_a_row_without_a_held_out_fold(self):
        x = np.arange(12, dtype=float).reshape(-1, 1)
        member = np.tile([0, 1], 6)
        folds = np.repeat([0, 1, 2], 4)
        folds[-1] = -1
        with self.assertRaises(ValueError):
            crossfit(x, x[:, 0], member, DummyRegressor(), DummyClassifier(),
                     3, 42, fold_ids=folds)

    def test_nested_deletions_follow_baseline_weights_even_if_refit_ranking_changes(self):
        ids = np.arange(16)
        member = (ids < 4).astype(int)
        frame = pd.DataFrame({'id': ids, 'nsw_control': member, 're78': ids + 2.})
        config = {'covariates': ['id'], 'outcome': 're78', 'n_splits': 2}
        original_folds = ids % 2
        baseline_odds = np.arange(1., 17.)
        retained = []

        def crossfit_fixture(x, y, d, reg, clf, splits, seed, *, fold_ids=None):
            ids_in_fit = x[:, 0]
            retained.append(ids_in_fit.tolist())
            assigned = original_folds[ids_in_fit]
            if fold_ids is None:
                weights = baseline_odds
            else:
                np.testing.assert_array_equal(fold_ids, assigned)
                # The refits give the lowest original IDs the highest weights.
                weights = 17 - baseline_odds[ids_in_fit]
            return np.zeros(len(y)), weights / (1 + weights), assigned, []

        with patch.object(untreated, 'crossfit', side_effect=crossfit_fixture), patch.object(
            untreated, 'models', return_value=(None, None)
        ):
            _, deletions, _, _ = untreated.fit_and_delete(frame, 'fixture', config, 42, [1, 3])
        self.assertEqual(retained, [ids.tolist(), ids[:-1].tolist(), ids[:-3].tolist()])
        for result, count in zip(deletions, [1, 3]):
            weight = baseline_odds[-count:]
            self.assertAlmostEqual(result['removed_weight_share'], weight.sum()/baseline_odds[4:].sum())
            fixed_change = np.dot(weight, frame.re78.iloc[-count:]) / member.sum()
            self.assertAlmostEqual(result['fixed_prediction_change'], fixed_change)


if __name__ == '__main__':
    unittest.main()
