"""Known-truth designs: synthetic outcome units, constant ATT=2 by default."""
import numpy as np
from scipy.special import expit


def generate(scenario, n, seed, tau=2.):
    if scenario not in {'linear', 'nonlinear', 'weak_overlap', 'hidden_confounding'}:
        raise ValueError('Unknown scenario')
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 8))
    u, noise, uniform = rng.normal(size=n), rng.normal(size=n), rng.uniform(size=n)
    logit = -1.5 + .6*x[:, 0] - .4*x[:, 1]
    m0 = x[:, 0] + x[:, 1] + .5*x[:, 2]
    if scenario in {'nonlinear', 'weak_overlap'}:
        logit = -1.5 + .9*np.sin(x[:, 0]) + .6*(x[:, 1]**2-1)
        m0 = 2*np.sin(x[:, 0]) + (x[:, 1]**2-1) + .5*x[:, 2]
    if scenario == 'weak_overlap':
        logit = -1.5 + 3*(logit+1.5)
    if scenario == 'hidden_confounding':
        logit = logit + 1.2*u
        m0 = m0 + 1.5*u
    e = expit(logit)
    d = (uniform < e).astype(int)
    y0 = m0 + noise
    y1 = y0 + tau
    y = np.where(d == 1, y1, y0)
    return x, y, d, {'y0': y0, 'y1': y1, 'true_propensity_including_u': e, 'true_att': tau}


def summarize(frame):
    """Keep failures explicit; summaries of bias/RMSE are conditional on success."""
    rows = []
    for (scenario, learner), group in frame.groupby(['scenario', 'learner'], sort=False):
        good = group[group.status == 'ok']
        errors = good.estimate.to_numpy()-good.true_att.to_numpy()
        total, count = len(group), len(good)
        covered = good.covered.astype(float).to_numpy()
        coverage = float(covered.mean()) if count else np.nan
        rmse = float(np.sqrt(np.mean(errors**2))) if count else np.nan
        z = 1.959963984540054
        center = (coverage+z*z/(2*count))/(1+z*z/count) if count else np.nan
        half = z*np.sqrt(coverage*(1-coverage)/count+z*z/(4*count*count))/(1+z*z/count) if count else np.nan
        rows.append({'scenario': scenario, 'learner': learner, 'attempted': total,
                     'successful': count, 'failures': total-count,
                     'failure_rate': (total-count)/total,
                     'bias': float(errors.mean()) if count else np.nan,
                     'bias_mcse': float(errors.std(ddof=1)/np.sqrt(count)) if count > 1 else np.nan,
                     'rmse': rmse,
                     'rmse_mcse': float(np.std(errors**2, ddof=1)/(2*rmse*np.sqrt(count))) if count > 1 and rmse > 0 else np.nan,
                     'coverage_wilson_low': max(0., center-half) if count else np.nan,
                     'coverage_wilson_high': min(1., center+half) if count else np.nan,
                     'coverage': coverage,
                     'coverage_mcse': float(np.sqrt(coverage*(1-coverage)/count)) if count else np.nan,
                     'covered_fraction_all_attempts': float(covered.sum()/total),
                     'mean_interval_width': float((good.ci95_high-good.ci95_low).mean()),
                     'mean_effective_controls': float(good.ess.mean()),
                     'mean_treated_n': float(good.treated_n.mean())})
    import pandas as pd
    return pd.DataFrame(rows)
