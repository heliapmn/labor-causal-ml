import unittest
import numpy as np

from labor_causal_ml.gap_inference import gap_inference, LEARNERS


class PairedGapTests(unittest.TestCase):
    def setUp(self):
        self.trainees = np.array([3., 1., 7., 6., 12.])
        self.randomized_controls = np.array([7., 4., 1., 0.])
        self.controls = {'CPS1': np.array([2., 6., 5., 4.]),
                         'PSID1': np.array([1., 8., 2., 6., 7., 1.])}
        self.fits = {}
        for source, controls in self.controls.items():
            outcomes = np.r_[self.trainees, controls]
            assigned = np.r_[np.ones(len(self.trainees)), np.zeros(len(controls))]
            # In this design the fitted ATT simplifies to the difference of sample means.
            for learner in LEARNERS:
                self.fits[source, learner] = {'y': outcomes.copy(), 'd': assigned.copy(),
                                              'm0': np.zeros_like(outcomes),
                                              'e': np.full(len(outcomes), assigned.mean())}

    def _infer(self):
        return gap_inference(self.trainees, self.randomized_controls, self.fits, draws=2048, seed=7)

    def test_paired_variances_exact_when_treated_earnings_cancel(self):
        result = self._infer()
        for row in result['contrasts'].itertuples():
            a = self.controls[row.left.split(':')[0]]
            b = (self.randomized_controls if row.right == 'NSW'
                 else self.controls[row.right.split(':')[0]])
            self.assertAlmostEqual(row.estimate, b.mean()-a.mean())
            self.assertAlmostEqual(row.standard_error**2, a.var(ddof=1)/len(a) + b.var(ddof=1)/len(b))
        covariance = result['estimator_covariance']
        shared = self.trainees.var(ddof=1)/len(self.trainees)
        self.assertAlmostEqual(covariance.loc['CPS1:boosting', 'PSID1:ridge_logit'], shared)
        self.assertAlmostEqual(covariance.loc['NSW','NSW'], shared + self.randomized_controls.var(ddof=1)/len(self.randomized_controls))
        # Learners here are duplicates; exact linear constraints make the six-by-six covariance singular.
        self.assertEqual(np.linalg.matrix_rank(result['contrast_covariance']), 2)
        self.assertTrue(np.isfinite(result['contrasts'].p_value_fwer).all())

    def test_nonconstant_contributions_and_common_survey_controls(self):
        cps = self.fits['CPS1','boosting']
        cps['m0'] = np.array([1., 2., 0., -3., 7., 0., 1., 2., 3.])
        cps['e'] = np.array([.7, .3, .1, .6, .2, .8, .25, .6, .15])
        result = self._infer()
        nt = len(self.trainees)
        ctl = self.controls['CPS1']
        odds = cps['e'][nt:] / (1 - cps['e'][nt:])
        control_term = -odds * (ctl - cps['m0'][nt:]) / nt
        expected_gap_var = (cps['m0'][:nt].var(ddof=1)/nt
                            + len(ctl)*control_term.var(ddof=1)
                            + self.randomized_controls.var(ddof=1)/len(self.randomized_controls))
        pairs = result['contrasts'].set_index(['learner','contrast'])
        self.assertAlmostEqual(pairs.loc[('boosting','CPS1-NSW'), 'standard_error']**2, expected_gap_var)
        expected_model_cov = (np.cov(self.trainees, self.trainees-cps['m0'][:nt], ddof=1)[0,1]/nt
                              + len(ctl)*np.cov(-ctl/len(ctl), control_term, ddof=1)[0,1])
        self.assertAlmostEqual(result['estimator_covariance'].loc['CPS1:ridge_logit','CPS1:boosting'], expected_model_cov)
        for index, row in pairs.iterrows():
            by_source = result['variance_components'].set_index(['learner','contrast']).loc[[index]]
            self.assertAlmostEqual(by_source.variance.sum(), row.standard_error**2)
            self.assertGreaterEqual(row.p_value_fwer, row.p_value)
            self.assertLessEqual(row.simul_ci95_low, row.ci95_low)
            self.assertGreaterEqual(row.simul_ci95_high, row.ci95_high)

    def test_shifting_all_treated_outcomes_does_not_change_gaps(self):
        before = self._infer()['contrasts']
        self.trainees += 1000
        for fit in self.fits.values():
            fit['y'][:len(self.trainees)] += 1000
        after = self._infer()['contrasts']
        np.testing.assert_allclose(before.estimate, after.estimate, atol=1e-10)
        np.testing.assert_allclose(before.standard_error, after.standard_error, atol=1e-10)

    def test_rejects_misaligned_rows(self):
        for idx in [slice(0, 5), slice(5, None)]:
            with self.subTest(idx=idx):
                fit = self.fits['CPS1','boosting']; old = fit['y'].copy()
                fit['y'][idx] = fit['y'][idx][::-1]
                with self.assertRaisesRegex(ValueError, 'match|align'):
                    self._infer()
                fit['y'] = old

    def test_invalid_fits_or_draws_rejected(self):
        with self.assertRaisesRegex(ValueError, 'draws'):
            gap_inference(self.trainees, self.randomized_controls, self.fits, draws=1)
        self.fits.pop(('CPS1','boosting'))
        with self.assertRaisesRegex(ValueError, 'four'):
            self._infer()


if __name__ == '__main__':
    unittest.main()
