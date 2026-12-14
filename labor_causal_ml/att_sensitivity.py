"""Omitted-variable sensitivity of the untreated counterfactual mean in an ATT.

Work in the distribution of controls C. For target trainees T the Riesz
representer is the covariate density ratio w = dP_T / dP_C. Adding latent U
changes the missing mean; the observed trainee outcome mean is the same in
both specifications. The resulting Cauchy–Schwarz bound is the product of
the L2(C) changes in the untreated regression and in this density ratio.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from .estimators import att_score


Z_975 = norm.ppf(.975)


def sensitivity_elements(y, d, m0, e):
    """Estimate orthogonal moments from held-out predictions in the original row order."""
    y, d, m0, e = (np.asarray(a, dtype=float) for a in (y, d, m0, e))
    result, phi_theta = att_score(y, d, m0, e)
    target = d == 1
    controls = ~target
    p = d.mean()
    w = ((1 - p) / p) * e / (1 - e)
    survey_residual2 = (y[controls] - m0[controls]) ** 2
    sigma2 = survey_residual2.mean()
    target_w = w[target].mean()
    control_w2 = np.square(w[controls])
    plugin_nu2 = control_w2.mean()

    # At the true ratio E_T[w] = E_C[w²]. This variational score cancels
    # first-order errors in w, unlike the plug-in squared ratio alone.
    nu2 = 2 * target_w - plugin_nu2
    if not np.isfinite(nu2) or nu2 <= 0:
        raise ValueError(f'Nonpositive or nonfinite orthogonal density-ratio moment: {nu2}. '
                         f'Inspect overlap and ratio fit (plug-in second moment {plugin_nu2}).')
    if not np.isfinite(sigma2) or sigma2 <= 0:
        raise ValueError('A positive finite untreated residual variance is needed for sensitivity inference.')

    # The conditional expectations use random sample arm proportions. Center
    # each component in its own group before converting to pooled influences.
    phi_sigma2 = np.zeros_like(y)
    phi_sigma2[controls] = (survey_residual2 - sigma2) / (1 - p)
    phi_nu2 = np.empty_like(y)
    phi_nu2[target] = 2 * (w[target] - target_w) / p
    phi_nu2[controls] = -(control_w2 - plugin_nu2) / (1 - p)
    scale = np.sqrt(sigma2 * nu2)
    phi_scale = (nu2 * phi_sigma2 + sigma2 * phi_nu2) / (2 * scale)
    return {'estimate': result['estimate'], 'standard_error': result['standard_error'],
            'sigma2': float(sigma2), 'nu2': float(nu2), 'scale': float(scale),
            'plugin_nu2': float(plugin_nu2), 'nu2_standard_error': _standard_error(phi_nu2),
            'scale_standard_error': _standard_error(phi_scale),
            'phi_theta': phi_theta, 'phi_scale': phi_scale}


def _standard_error(influence):
    return float(np.sqrt(np.mean(influence ** 2) / len(influence)))


def sensitivity_bounds(elements, cf_y, cf_d, rho=1.):
    """Worst-case point bounds and two-sided 95% outer envelope at fixed strengths.

    cf_y is the fraction of short-model untreated residual variance explained
    by U. cf_d is the fraction of the long-model density-ratio second moment
    attributable to U. rho sets absolute alignment between both omitted pieces.
    """
    if not (0 <= cf_y <= 1 and 0 <= cf_d < 1 and -1 <= rho <= 1):
        raise ValueError('Need 0 <= cf_y <= 1, 0 <= cf_d < 1, and |rho| <= 1.')
    strength = abs(rho) * np.sqrt(cf_y * cf_d / (1 - cf_d))
    bias = strength * elements['scale']
    lower, upper = elements['estimate'] - bias, elements['estimate'] + bias
    se_lower = _standard_error(elements['phi_theta'] - strength * elements['phi_scale'])
    se_upper = _standard_error(elements['phi_theta'] + strength * elements['phi_scale'])
    return {'bias_bound': bias, 'lower': lower, 'upper': upper,
            'se_lower': se_lower, 'se_upper': se_upper,
            'ci_low': lower - Z_975 * se_lower, 'ci_high': upper + Z_975 * se_upper}


def robustness_values(elements):
    """Equal-strength tipping points plus joint loadings for arbitrary benchmark rays."""
    estimate = elements['estimate']
    scale = elements['scale']
    point_strength = abs(estimate) / scale
    toward_null = np.sign(estimate) * elements['phi_theta']

    def confidence_margin(strength):
        se = _standard_error(toward_null - strength * elements['phi_scale'])
        return abs(estimate) - strength * scale - Z_975 * se

    ci_strength = 0.
    if confidence_margin(0.) > 0:
        ci_strength = brentq(confidence_margin, 0., point_strength, xtol=1e-14)

    # Invert strength = c / sqrt(1 - c) without subtracting nearly equal numbers.
    def equal_fraction(strength):
        return 2 * strength / (np.hypot(strength, 2.) + strength)

    return {'rv_point': equal_fraction(point_strength), 'rv_ci': equal_fraction(ci_strength),
            'point_strength': point_strength, 'ci_strength': ci_strength}


def calibrate_benchmark(full, short):
    """Calibrate fractions for observed variables added to the reduced model.

    Population projection identities imply nonnegative gains in both moments.
    Held-out estimates can violate nesting. Preserve the signed raw fractions
    and flag unsupported calibrations. rho is diagnostic and may exceed the
    theoretical range in empirical estimates.
    """
    gain_y = short['sigma2'] - full['sigma2']
    gain_d = full['nu2'] - short['nu2']
    raw_y = gain_y / short['sigma2']
    raw_d = gain_d / full['nu2']
    valid_y, valid_d = raw_y >= 0, raw_d >= 0
    status = {(True, True): 'ok', (False, True): 'nonmonotone_outcome',
              (True, False): 'nonmonotone_ratio', (False, False): 'nonmonotone_both'}[valid_y, valid_d]
    delta = short['estimate'] - full['estimate']
    rho = delta / np.sqrt(gain_y * gain_d) if gain_y > 0 and gain_d > 0 else np.nan
    return {'benchmark_cf_y': raw_y if valid_y else np.nan,
            'benchmark_cf_d': raw_d if valid_d else np.nan,
            'cf_y_raw': raw_y, 'cf_d_raw': raw_d, 'calibration_status': status,
            'delta_theta': delta, 'benchmark_rho': rho}
