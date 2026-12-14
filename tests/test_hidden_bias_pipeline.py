import unittest

import numpy as np

from run_hidden_bias import benchmark_multiple


class BenchmarkScalingTests(unittest.TestCase):
    def test_scales_both_fractions_before_applying_the_bound(self):
        y, d, k, rho = .09, .42, .65, .25
        strength = rho * np.sqrt((k*y) * (k*d) / (1 - k*d))
        self.assertAlmostEqual(benchmark_multiple(strength, y, d, rho), k)

    def test_unreachable_and_already_zero_bounds(self):
        self.assertTrue(np.isnan(benchmark_multiple(10., .6, .001)))
        self.assertTrue(np.isnan(benchmark_multiple(.2, .4, .3, alignment=0.)))
        self.assertEqual(benchmark_multiple(0., .4, .3, alignment=0.), 0.)
