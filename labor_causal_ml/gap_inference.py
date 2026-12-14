"""Joint, source-stratified influence-function inference for the NSW, CPS and PSID estimates."""
from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import norm

from .estimators import att_score


SURVEYS = ('CPS1', 'PSID1')
LEARNERS = ('ridge_logit', 'boosting')


def _outcomes(values, label):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError(f'{label} requires at least two finite outcomes in a vector')
    return values


def _studentized_maxima(covariance, draws, seed):
    """Gaussian multiplier distribution, simulated in the dimension of the gaps.

    Linear identities among pairwise contrasts make the correlation singular.
    Discard only roundoff-level eigenvalues when constructing its square root.
    The covariance passed in contains only gaps with positive standard errors.
    """
    se = np.sqrt(covariance.diagonal())
    correlation = covariance / np.outer(se, se)
    eigenvalues, eigenvectors = np.linalg.eigh(correlation)
    tolerance = 64 * np.finfo(float).eps * len(se) * max(1., eigenvalues.max())
    if eigenvalues.min() < -tolerance:
        raise ValueError('Contrast correlation is not positive semidefinite')
    keep = eigenvalues > tolerance
    factor = eigenvectors[:, keep] * np.sqrt(eigenvalues[keep])
    rng = np.random.default_rng(seed)
    samples = rng.standard_normal((draws, keep.sum())) @ factor.T
    return np.max(np.abs(samples), axis=1)


def gap_inference(trainee_y, experimental_control_y, observational, *, draws=100000,
                  seed=20261214, alpha=.05):
    """Compare all three sources within each learner, conditional on source counts.

    Each (survey, learner) dict supplies held-out m0/e predictions and y/d in
    source order: all NSW trainees followed by that survey's untreated controls.
    The caller must guarantee source-row identity across uses, including ties in y.
    Four disjoint groups of independent people are assumed. Each person's vector
    contains their contributions to every estimate for which their data were used.
    """
    if alpha != .05:
        raise ValueError('This procedure reports 95% confidence intervals (alpha=.05)')
    if not isinstance(draws, (int, np.integer)) or draws < 100:
        raise ValueError('Use at least 100 Gaussian draws for family-wise inference')
    treated = _outcomes(trainee_y, 'Trainees')
    experimental = _outcomes(experimental_control_y, 'Experimental controls')
    keys = list(product(SURVEYS, LEARNERS))
    if set(keys) != set(observational):
        raise ValueError('Expected the four CPS1 and PSID1 learner fits')

    names = ['NSW', *(f'{survey}:{learner}' for survey, learner in keys)]
    sample_names, learner_names = ['NSW'], ['none']
    n_params = len(names)
    raw = {'NSW trainees': np.zeros((len(treated), n_params)),
           'NSW controls': np.zeros((len(experimental), n_params))}
    raw['NSW trainees'][:, 0] = treated / len(treated)
    raw['NSW controls'][:, 0] = -experimental / len(experimental)
    estimates = [treated.mean() - experimental.mean()]
    survey_outcomes = {}
    for col, (survey, learner) in enumerate(keys, 1):
        fit = observational[survey, learner]
        if not {'y', 'd', 'm0', 'e'}.issubset(fit):
            raise ValueError('Each learner needs y, d, m0 and e')
        y, d, m0, e = (np.asarray(fit[key], dtype=float) for key in ('y', 'd', 'm0', 'e'))
        result, phi = att_score(y, d, m0, e)
        n_t = len(treated)
        if not (np.all(d[:n_t] == 1) and np.all(d[n_t:] == 0)
                and np.array_equal(y[:n_t], treated)):
            raise ValueError('Shared trainee outcomes and row order must match the benchmark')
        if survey in survey_outcomes and not np.array_equal(survey_outcomes[survey], y[n_t:]):
            raise ValueError(f'{survey} controls must align across learners')
        if survey not in survey_outcomes:
            survey_outcomes[survey] = y[n_t:]
            raw[survey] = np.zeros((len(y)-n_t, n_params))
        # att_score returns the pooled IF (contains 1/p, where p=n_t/len(y)).
        # Dividing by len(y) turns it into this person's contribution to the estimate.
        raw['NSW trainees'][:, col] = phi[:n_t] / len(y)
        raw[survey][:, col] = phi[n_t:] / len(y)
        estimates.append(result['estimate'])
        sample_names.append(survey)
        learner_names.append(learner)

    # Subtract a separate mean in each source, since group sample sizes are fixed.
    # The n/(n-1) correction reproduces the usual sample variance of a group mean.
    factors = {source: (matrix-matrix.mean(axis=0)) * np.sqrt(len(matrix)/(len(matrix)-1))
               for source, matrix in raw.items()}
    est_cov = sum(matrix.T @ matrix for matrix in factors.values())
    descriptions, contrast_vectors = [], []
    for learner in LEARNERS:
        for left, right in [('CPS1', 'NSW'), ('PSID1', 'NSW'), ('PSID1', 'CPS1')]:
            left_name = f'{left}:{learner}'
            right_name = 'NSW' if right == 'NSW' else f'{right}:{learner}'
            vector = np.zeros(n_params)
            vector[names.index(left_name)], vector[names.index(right_name)] = 1, -1
            descriptions.append({'learner': learner, 'contrast': f'{left}-{right}',
                                 'left': left_name, 'right': right_name})
            contrast_vectors.append(vector)
    contrast_matrix = np.stack(contrast_vectors)
    differences = contrast_matrix @ np.asarray(estimates)
    # Take within-person differences before squaring. Shared signed contributions
    # can cancel, which subtraction of two independent marginal variances loses.
    gap_factors = {source: matrix @ contrast_matrix.T for source, matrix in factors.items()}
    gap_cov = sum(matrix.T @ matrix for matrix in gap_factors.values())
    se = np.sqrt(gap_cov.diagonal())
    point_critical = norm.isf(alpha/2)
    positive = se > 0
    maxima = (_studentized_maxima(gap_cov[np.ix_(positive, positive)], draws, seed)
              if positive.any() else np.empty(0))
    joint_critical = (max(point_critical, float(np.quantile(maxima, 1-alpha, method='higher')))
                      if len(maxima) else None)
    rows, component_rows = [], []
    for i, label in enumerate(descriptions):
        diff, error = differences[i], se[i]
        summary = {**label, 'estimate': diff, 'standard_error': error}
        if positive[i]:
            t_abs = abs(diff/error)
            p_one = 2*norm.sf(t_abs)
            # The exact adjusted tail is at least the marginal normal tail.
            p_joint = max(p_one, (1+np.count_nonzero(maxima >= t_abs))/(draws+1))
            summary.update(ci95_low=diff-point_critical*error, ci95_high=diff+point_critical*error,
                           p_value=p_one, simul_ci95_low=diff-joint_critical*error,
                           simul_ci95_high=diff+joint_critical*error, p_value_fwer=p_joint)
        else:
            # No estimated variation to studentize. Preserve the point estimate and flag inference.
            summary.update(dict.fromkeys(('ci95_low', 'ci95_high', 'p_value', 'simul_ci95_low',
                                          'simul_ci95_high', 'p_value_fwer'), np.nan))
        rows.append(summary)
        for source, matrix in gap_factors.items():
            component_rows.append({'learner': label['learner'], 'contrast': label['contrast'],
                                   'source': source, 'variance': matrix[:, i] @ matrix[:, i]})
    labels = [r['learner']+':'+r['contrast'] for r in rows]
    return {'estimates': pd.DataFrame({'estimator': names, 'sample': sample_names, 'learner': learner_names,
                                       'estimate': estimates, 'standard_error': np.sqrt(est_cov.diagonal())}),
            'contrasts': pd.DataFrame(rows), 'variance_components': pd.DataFrame(component_rows),
            'estimator_covariance': pd.DataFrame(est_cov, index=names, columns=names),
            'contrast_covariance': pd.DataFrame(gap_cov, index=labels, columns=labels),
            'metadata': {'method': 'source-stratified Gaussian influence-function multiplier',
                         'multiplier_seed': seed, 'multiplier_draws': draws, 'alpha': alpha,
                         'joint_max_t_critical': joint_critical, 'contrasts_in_family': len(rows),
                         'studentized_contrasts': int(sum(positive)),
                         'source_counts': {key: len(mat) for key, mat in raw.items()}}}
