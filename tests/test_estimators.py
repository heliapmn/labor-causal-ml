import unittest
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.linear_model import LinearRegression, LogisticRegression
from labor_causal_ml.estimators import att_score, crossfit


class RecordingOutcome(BaseEstimator):
    def fit(self, x, y):
        # The test embeds unique row IDs in the first feature, never in real fitting.
        self.seen_ = set(x[:, 0])
        if any(int(i) % 2 for i in self.seen_):
            raise AssertionError('Treated outcome used to fit control regression')
        return self

    def predict(self, x):
        if self.seen_.intersection(x[:, 0]):
            raise AssertionError('Prediction leaked a training observation')
        return np.zeros(len(x))


class RecordingPropensity(BaseEstimator):
    def fit(self, x, y):
        self.seen_ = set(x[:, 0])
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, x):
        if self.seen_.intersection(x[:, 0]):
            raise AssertionError('Prediction leaked a training observation')
        return np.full((len(x), 2), .5)


class EstimatorTests(unittest.TestCase):
    def setUp(self):
        # Exact finite population: X=0 has e=.2, X=1 has e=.8.
        self.x = np.repeat([0, 1], 10)
        self.d = np.array([1]*2+[0]*8+[1]*8+[0]*2)
        self.m = 10+4*self.x
        self.e = .2+.6*self.x
        self.y = self.m+3*self.d

    def test_correct_outcome_wrong_propensity(self):
        result, phi = att_score(self.y, self.d, self.m, np.full(20, .5))
        self.assertAlmostEqual(result['estimate'], 3)
        # Catches using uncentered score variance or subtracting theta instead of D*theta/p.
        np.testing.assert_allclose(phi, 0, atol=1e-12)
        self.assertAlmostEqual(result['standard_error'], 0)

    def test_correct_propensity_wrong_outcome(self):
        result, phi = att_score(self.y, self.d, np.zeros(20), self.e)
        self.assertAlmostEqual(result['estimate'], 3)
        self.assertAlmostEqual(phi.mean(), 0)

    def test_both_wrong_can_fail(self):
        result, _ = att_score(self.y, self.d, np.zeros(20), np.full(20, .5))
        self.assertGreater(abs(result['estimate']-3), 1)

    def test_matches_reference_score_and_jacobian(self):
        m = np.full(20, 7.)
        result, phi = att_score(self.y, self.d, m, self.e)
        p = self.d.mean()
        psi_a = -self.d/p
        psi_b = (self.d*(self.y-m)-(1-self.d)*self.e/(1-self.e)*(self.y-m))/p
        theta = -psi_b.mean()/psi_a.mean()
        reference_se = np.sqrt(np.mean((psi_a*theta+psi_b)**2)/(len(self.d)*psi_a.mean()**2))
        self.assertAlmostEqual(result['estimate'], theta)
        self.assertAlmostEqual(result['standard_error'], reference_se)

    def test_crossfitting_no_training_row_predictions(self):
        x = np.arange(100).reshape(-1, 1)
        d = np.arange(100) % 2
        m, e, folds, audit = crossfit(x, np.zeros(100), d, RecordingOutcome(), RecordingPropensity())
        np.testing.assert_array_equal(np.bincount(folds), [20]*5)
        self.assertEqual(len(audit), 5)
        self.assertTrue(np.isfinite(m).all() and np.isfinite(e).all())

    def test_recovery_with_fitted_models(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(5000, 3))
        e = 1/(1+np.exp(-.4*x[:, 0]))
        d = rng.binomial(1, e)
        y = 2*d+x[:, 0]+x[:, 1]+rng.normal(size=len(d))
        m, fitted_e, _, _ = crossfit(x, y, d, LinearRegression(), LogisticRegression(), seed=42)
        result, _ = att_score(y, d, m, fitted_e)
        self.assertLess(abs(result['estimate']-2), .12)

    def test_rejects_boundary_propensities(self):
        with self.assertRaises(ValueError):
            att_score(self.y, self.d, self.m, np.ones(20))

    def test_rejects_missing_values(self):
        y = self.y.astype(float); y[0] = np.nan
        with self.assertRaises(ValueError):
            att_score(y, self.d, self.m, self.e)

    def test_rejects_insufficient_arm_size(self):
        with self.assertRaises(ValueError):
            crossfit(np.ones((10, 2)), np.ones(10), np.array([1]+[0]*9), LinearRegression(), LogisticRegression())


if __name__ == '__main__':
    unittest.main()
