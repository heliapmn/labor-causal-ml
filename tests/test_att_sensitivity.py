import unittest

import numpy as np

from labor_causal_ml.att_sensitivity import (
    Z_975, calibrate_benchmark, robustness_values, sensitivity_bounds, sensitivity_elements)
from labor_causal_ml.estimators import att_score


class ATTSensitivityTests(unittest.TestCase):
    def setUp(self):
        # Two groups of eight survey controls, with stratum means 0 and 4 and
        # variance 1 within each. The eight trainees have stratum shares 1/4 and 3/4.
        self.d = np.repeat([0., 1.], [16, 8])
        self.u = np.repeat([0, 1, 0, 1], [8, 8, 2, 6])
        self.y = np.r_[np.tile([-1., 1.], 4), np.tile([3., 5.], 4), np.full(8, 10.)]
        self.e = np.where(self.u == 0, 2/10, 6/14)
        self.full = sensitivity_elements(self.y, self.d, 4*self.u, self.e)
        self.short = sensitivity_elements(self.y, self.d, np.full(24, 2.), np.full(24, 8/24))

    def test_population_projection_and_sharp_bound(self):
        self.assertAlmostEqual(self.short['sigma2'], 5.)
        self.assertAlmostEqual(self.full['sigma2'], 1.)
        self.assertAlmostEqual(self.short['nu2'], 1.)
        self.assertAlmostEqual(self.full['nu2'], 1.25)
        benchmark = calibrate_benchmark(self.full, self.short)
        self.assertAlmostEqual(benchmark['benchmark_cf_y'], .8)
        self.assertAlmostEqual(benchmark['benchmark_cf_d'], .2)
        self.assertAlmostEqual(benchmark['benchmark_rho'], 1.)
        self.assertAlmostEqual(benchmark['delta_theta'], 1.)
        self.assertEqual(benchmark['calibration_status'], 'ok')
        bound = sensitivity_bounds(self.short, .8, .2)
        self.assertAlmostEqual(bound['lower'], self.full['estimate'])

    def test_joint_influences_against_distributional_finite_differences(self):
        # Recompute the *population* target and scale at nearby distributions,
        # including conditional group probabilities, density ratios and regressions.
        def exact_parameters(masses):
            target_prob = masses[self.d == 1].sum()
            control_prob = 1 - target_prob
            mu0, sigma2, nu2 = 0., 0., 0.
            for u in (0, 1):
                control = (self.d == 0) & (self.u == u)
                target = (self.d == 1) & (self.u == u)
                c = masses[control].sum() / control_prob
                t = masses[target].sum() / target_prob
                mu = np.average(self.y[control], weights=masses[control])
                sigma2 += np.dot(masses[control], (self.y[control] - mu)**2) / control_prob
                nu2 += t**2 / c
                mu0 += t * mu
            target_y = np.average(self.y[self.d == 1], weights=masses[self.d == 1])
            return np.array([target_y - mu0, np.sqrt(sigma2 * nu2)])

        probs = np.full(len(self.d), 1 / len(self.d))
        for i in (0, 1, 8, 9, 17, 18):
            direction = -probs.copy()
            direction[i] += 1
            delta = 1e-6 * direction
            numerical_if = (exact_parameters(probs + delta) - exact_parameters(probs - delta)) / 2e-6
            np.testing.assert_allclose(numerical_if, [self.full['phi_theta'][i], self.full['phi_scale'][i]],
                                       atol=1e-8)

    def test_zero_strength_recovers_published_score_and_interval(self):
        original, _ = att_score(self.y, self.d, 4*self.u, self.e)
        for bounds in (sensitivity_bounds(self.full, .4, 0), sensitivity_bounds(self.full, .3, .2, rho=0)):
            self.assertAlmostEqual(bounds['lower'], original['estimate'])
            self.assertAlmostEqual(bounds['upper'], original['estimate'])
            self.assertAlmostEqual(bounds['ci_low'], original['ci95_low'])
            self.assertAlmostEqual(bounds['ci_high'], original['ci95_high'])

    def test_tipping_points_include_endpoint_uncertainty(self):
        for sign in (-1, 1):
            elements = sensitivity_elements(sign*self.y, self.d, sign*4*self.u, self.e)
            rv = robustness_values(elements)
            point = sensitivity_bounds(elements, rv['rv_point'], rv['rv_point'])
            ci = sensitivity_bounds(elements, rv['rv_ci'], rv['rv_ci'])
            self.assertAlmostEqual(point['lower' if sign > 0 else 'upper'], 0.)
            self.assertAlmostEqual(ci['ci_low' if sign > 0 else 'ci_high'], 0.)
            self.assertLess(rv['rv_ci'], rv['rv_point'])
        already_overlaps = {**self.full, 'estimate': .1 * Z_975 * self.full['standard_error']}
        self.assertEqual(robustness_values(already_overlaps)['rv_ci'], 0.)

    def test_nonmonotone_gains_and_invalid_overlap_are_flagged(self):
        benchmark = calibrate_benchmark(self.short, self.full)
        self.assertEqual(benchmark['calibration_status'], 'nonmonotone_both')
        self.assertLess(benchmark['cf_y_raw'], 0.)
        self.assertLess(benchmark['cf_d_raw'], 0.)
        self.assertTrue(np.isnan(benchmark['benchmark_cf_d']))
        with self.assertRaisesRegex(ValueError, 'density-ratio moment'):
            sensitivity_elements(self.y, self.d, 4*self.u, np.where(self.d == 0, .99, .01))
