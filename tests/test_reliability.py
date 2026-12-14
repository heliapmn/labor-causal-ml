import unittest
import numpy as np
import pandas as pd
from labor_causal_ml.simulation import generate, summarize


class ReliabilityTests(unittest.TestCase):
    def test_potential_outcomes_and_observed_consistency(self):
        for name in ['linear', 'nonlinear', 'weak_overlap', 'hidden_confounding']:
            x, y, d, truth = generate(name, 1000, 123)
            self.assertEqual(x.shape, (1000, 8))
            np.testing.assert_allclose(truth['y1']-truth['y0'], 2.)
            np.testing.assert_allclose(y, np.where(d == 1, truth['y1'], truth['y0']))
            self.assertTrue(0 < d.sum() < len(d))

    def test_reproducibility(self):
        a = generate('nonlinear', 100, 42)
        b = generate('nonlinear', 100, 42)
        for x, y in zip(a[:3], b[:3]): np.testing.assert_array_equal(x, y)

    def test_weaker_overlap_in_design(self):
        _, _, _, base = generate('nonlinear', 10000, 42)
        _, _, _, weak = generate('weak_overlap', 10000, 42)
        self.assertGreater(np.mean(weak['true_propensity_including_u'] > .95),
                           np.mean(base['true_propensity_including_u'] > .95))

    def test_failures_remain_in_denominator(self):
        rows = [dict(scenario='test', learner='test', status=s, estimate=e, true_att=2.,
                     covered=c, ci95_low=0., ci95_high=4., ess=10., treated_n=5)
                for s,e,c in [('ok',1.,1),('ok',3.,0),('failed',np.nan,np.nan)]]
        result=summarize(pd.DataFrame(rows)).iloc[0]
        self.assertEqual(result.failures,1)
        self.assertEqual(result.bias,0)
        self.assertEqual(result.rmse,1)
        self.assertEqual(result.coverage,.5)
        self.assertAlmostEqual(result.covered_fraction_all_attempts,1/3)

    def test_zero_coverage_still_has_uncertainty(self):
        rows = [dict(scenario='test', learner='test', status='ok', estimate=4., true_att=2.,
                     covered=0, ci95_low=3., ci95_high=5., ess=10., treated_n=5)]*100
        result=summarize(pd.DataFrame(rows)).iloc[0]
        self.assertAlmostEqual(result.coverage_wilson_low, 0.)
        self.assertGreater(result.coverage_wilson_high, .03)
        self.assertLess(result.coverage_wilson_high, .04)

    def test_unknown_design_rejected(self):
        with self.assertRaises(ValueError): generate('unknown',100,1)


if __name__=='__main__':unittest.main()
