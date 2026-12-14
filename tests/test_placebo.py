import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import run_placebo as placebo


class PlaceboTests(unittest.TestCase):
    def test_benchmark_and_surveys_share_only_the_same_trainees(self):
        nsw = pd.DataFrame({'treat': [0, 1, 0, 1], 're74': [12, 4, 28, 8],
                            're78': [200, 300, 400, 500]})
        cps = pd.DataFrame({'treat': [0, 0], 're74': [60, 80], 're78': [600, 800]})
        psid = pd.DataFrame({'treat': [0, 0], 're74': [80, 120], 're78': [20, 40]})
        sources = {'nsw_mixtape': (nsw, {}), 'cps_mixtape': (cps, {})}
        with patch.object(placebo, 'load_source', side_effect=sources.__getitem__), patch.object(
            placebo, 'load_psid', return_value=(psid, {})
        ):
            trainees, randomized, samples, raw, _ = placebo.assemble_samples()
        np.testing.assert_array_equal(trainees, [4, 8])
        np.testing.assert_array_equal(randomized, [12, 28])
        np.testing.assert_array_equal(samples['CPS1'].re74, [4, 8, 60, 80])
        np.testing.assert_array_equal(samples['PSID1'].re74, [4, 8, 80, 120])
        self.assertEqual(raw.set_index('sample').unadjusted_gap.to_dict(),
                         {'NSW': -14, 'CPS1': -64, 'PSID1': -94})

    def test_only_specified_demographics_reach_each_1974_fit(self):
        frame = pd.DataFrame({
            'treat': [1, 1, 0, 0], 'age': [22, 24, 23, 28],
            'educ': [11, 12, 8, 14], 'black': [1, 0, 1, 0],
            'hisp': [0, 1, 0, 0], 'marr': [1, 1, 0, 0],
            'nodegree': [1, 0, 1, 0], 're74': [10, 25, 30, 45],
            're75': [110, 125, 130, 145], 're78': [210, 225, 230, 245],
        })
        expected = {
            'stable_indicators': ['black', 'hisp'],
            'all_demographics': ['age', 'educ', 'black', 'hisp', 'marr', 'nodegree'],
        }
        config = {'learners': ['ridge_logit', 'boosting'], 'n_splits': 2}
        self.assertEqual(set(placebo.SPECIFICATIONS), set(expected))
        for spec, columns in expected.items():
            with self.subTest(spec=spec):
                with patch.object(placebo, 'models', return_value=(None, None)), patch.object(
                    placebo, 'crossfit', return_value=(np.zeros(4), np.full(4, .5), None, [])
                ) as train:
                    fits = placebo.fit_predictions({'CPS1': frame}, placebo.SPECIFICATIONS[spec], config, 42)
                self.assertEqual(train.call_count, len(config['learners']))
                for call in train.call_args_list:
                    x, y, d = call.args[:3]
                    np.testing.assert_array_equal(x, frame[columns].to_numpy())
                    np.testing.assert_array_equal(y, frame.re74)
                    np.testing.assert_array_equal(d, frame.treat)
                for learner in config['learners']:
                    np.testing.assert_array_equal(fits['CPS1', learner]['y'], frame.re74)

    def test_rejects_adding_the_outcome_or_later_earnings_to_predictors(self):
        for earnings in ('re74', 're75', 're78'):
            with self.subTest(earnings=earnings), self.assertRaises(ValueError):
                placebo.fit_predictions({}, ('black', 'hisp', earnings), {}, 42)


if __name__ == '__main__':
    unittest.main()
