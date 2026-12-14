"""Calibrate CPS trainee-ATT sensitivity to unobserved selection against prior earnings."""
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from labor_causal_ml.att_sensitivity import (
    calibrate_benchmark, robustness_values, sensitivity_bounds, sensitivity_elements)
from labor_causal_ml.data import FEATURES, load_source
from labor_causal_ml.estimators import crossfit
from run_causal_ml import models


ROOT = Path(__file__).resolve().parent
OMIT = {'re74': ('re74',), 're75': ('re75',), 're74_re75': ('re74', 're75')}
EQUAL_FRACTIONS = (0., .005, .01, .02, .03, .05, .1)
STRENGTH_PAIRS = tuple((fraction, fraction) for fraction in EQUAL_FRACTIONS) + ((.01, .05), (.05, .01))
ALIGNMENTS = (.5, 1.)


def benchmark_multiple(strength, cf_y, cf_d, alignment=1.):
    """Solve |rho| sqrt(k cf_y * k cf_d / (1 - k cf_d)) = strength."""
    if not (0 <= cf_y <= 1 and 0 <= cf_d < 1 and 0 <= alignment <= 1):
        return np.nan
    if strength == 0:
        return 0.
    if min(cf_y, cf_d, alignment) == 0:
        return np.nan
    s = strength / alignment
    k = 2 * s / (np.hypot(s * cf_d, 2 * np.sqrt(cf_y * cf_d)) + s * cf_d)
    if k * cf_y > 1 or k * cf_d >= 1:
        return np.nan
    return k


def benchmark_row(full, short, tipping):
    observed = calibrate_benchmark(full, short)
    cf_y = observed.pop('benchmark_cf_y')
    cf_d = observed.pop('benchmark_cf_d')
    rho = abs(observed['benchmark_rho'])
    row = {**observed, 'cf_y': cf_y, 'cf_d': cf_d, 'short_estimate': short['estimate'],
           'short_sigma2': short['sigma2'], 'short_nu2': short['nu2'], 'short_plugin_nu2': short['plugin_nu2']}
    valid = observed['calibration_status'] == 'ok'
    if valid:
        row.update(sensitivity_bounds(full, cf_y, cf_d))
    loading = np.sqrt(cf_y * cf_d / (1 - cf_d)) if valid else np.nan
    for label in ('point', 'ci'):
        strength = tipping[f'{label}_strength']
        row[f'{label}_multiple'] = benchmark_multiple(strength, cf_y, cf_d)
        row[f'observed_alignment_{label}_multiple'] = benchmark_multiple(strength, cf_y, cf_d, rho)
        row[f'rho_{label}_required'] = strength / loading if loading > 0 else np.nan
    return row


def original_inputs():
    config = json.loads((ROOT / 'configs/causal_ml.json').read_text())
    old = json.loads((ROOT / 'reports/causal_ml/manifest.json').read_text())
    if (config != old['config'] or config['covariates'] != FEATURES or config['outcome'] != 're78'):
        raise ValueError('The configuration differs from the published CPS analysis.')
    experiment, nsw_source = load_source('nsw_mixtape')
    controls, cps_source = load_source('cps_mixtape')
    frame = pd.concat([experiment.loc[experiment.treat == 1], controls], ignore_index=True)
    published = pd.read_csv(ROOT / 'reports/causal_ml/estimates.csv')
    reference = published.loc[published.method == 'DR ATT'].set_index(['learner', 'seed'])
    return frame, config, [nsw_source, cps_source], reference


def run():
    frame, config, sources, reference = original_inputs()
    y = frame[config['outcome']].to_numpy()
    d = frame.treat.to_numpy()
    levels, benchmarks, scenarios = [], [], []
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter('error', ConvergenceWarning)
        for learner in config['learners']:
            for seed in config['seeds']:
                print(f'Calibrating {learner} on split {seed}', flush=True)
                base = {'split_seed': seed, 'is_primary': seed == config['primary_seed'], 'learner': learner}
                pair = models(learner, config, seed)
                predictors = frame[config['covariates']]
                m, e, folds, _ = crossfit(predictors.to_numpy(), y, d, *pair, config['n_splits'], seed)
                full = sensitivity_elements(y, d, m, e)
                tipping = robustness_values(full)
                baseline = sensitivity_bounds(full, 0., 0.)
                expected = reference.loc[(learner, seed)]
                checks = [full['estimate'], full['standard_error'], baseline['ci_low'], baseline['ci_high']]
                errors = checks - expected[['estimate', 'standard_error', 'ci95_low', 'ci95_high']].to_numpy(dtype=float)
                np.testing.assert_allclose(errors, 0., atol=1e-6, rtol=0)
                levels.append({**base, **{k: v for k, v in full.items() if not k.startswith('phi_')},
                               'ci95_low': baseline['ci_low'], 'ci95_high': baseline['ci_high'],
                               'max_abs_reproduction_error': abs(errors).max(), **tipping})
                for omitted, columns in OMIT.items():
                    x = predictors.drop(columns=list(columns)).to_numpy()
                    m, e, heldout, _ = crossfit(x, y, d, *pair, config['n_splits'], seed, fold_ids=folds)
                    np.testing.assert_array_equal(folds, heldout)
                    short = sensitivity_elements(y, d, m, e)
                    benchmarks.append({**base, 'omitted': omitted, **benchmark_row(full, short, tipping)})
                for outcome_strength, weight_strength in STRENGTH_PAIRS:
                    for rho in ALIGNMENTS:
                        scenarios.append({**base, 'cf_y': outcome_strength, 'cf_d': weight_strength, 'abs_rho': rho,
                                          **sensitivity_bounds(full, outcome_strength, weight_strength, rho)})
    tables = {'full': pd.DataFrame(levels), 'benchmarks': pd.DataFrame(benchmarks),
              'scenarios': pd.DataFrame(scenarios)}
    manifest = {
        'run_at_utc': datetime.now(timezone.utc).isoformat(),
        'target': '1978 average treatment effect for NSW trainees using the CPS1 comparison sample, in 1982 US dollars.',
        'samples': {'nsw_trainees': int(d.sum()), 'cps_controls': int((d == 0).sum())},
        'sources': sources, 'model_settings': config, 'primary_learner': 'boosting',
        'primary_seed': config['primary_seed'], 'omitted_fields_by_benchmark': OMIT,
        'calibration': 'In controls, cf_y = 1 - sigma2_full/sigma2_short and cf_d = 1 - nu2_short/nu2_full. '
                       'Nu2 is the cross-fitted, orthogonal second moment of the trainee-to-control density ratio. '
                       'Nonmonotone raw gain estimates are flagged. The benchmark fractions come from restoring the '
                       'omitted variables to the reduced model and are then posed as hypothetical gains beyond the full model.',
        'multipliers': 'The benchmark ray is cf_y(k)=k*cf_y and cf_d(k)=k*cf_d. It is valid while cf_y(k)<=1 '
                       'and cf_d(k)<1. point_multiple and ci_multiple use worst-case alignment |rho|=1. '
                       'observed_alignment_* use the magnitude of the observed omission alignment and allow an adverse '
                       'direction. Missing multipliers indicate unsupported calibration, zero usable alignment, or an '
                       'unattainable threshold on that ray. rho_*_required can exceed 1, indicating that the zero '
                       'threshold cannot be reached at the unscaled benchmark fractions.',
        'uncertainty': 'The lower and upper sensitivity bounds each have their own influence-function standard error, '
                       'using the original iid-mixture variance convention and two-sided normal 95% critical value. '
                       'The outer interval treats confounding strengths and alignment as fixed. Estimated benchmark '
                       'calibration, split variation, and the original survey design are outside this interval.',
        'scenario_grid': {'outcome_and_weight_fraction_pairs': STRENGTH_PAIRS, 'absolute_alignments': ALIGNMENTS},
        'reproduction_tolerance_dollars': 1e-6,
        'max_abs_published_estimate_se_or_endpoint_difference': tables['full'].max_abs_reproduction_error.max(),
        'python': platform.python_version(),
        'versions': {p: version(p) for p in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'threadpoolctl')},
    }
    return tables, manifest


def main():
    from labor_causal_ml.hidden_bias_report import write_report

    tables, manifest = run()
    inputs = ('run_hidden_bias.py', 'run_causal_ml.py', 'labor_causal_ml/estimators.py',
              'labor_causal_ml/att_sensitivity.py', 'labor_causal_ml/hidden_bias_report.py',
              'labor_causal_ml/data.py', 'configs/causal_ml.json',
              'reports/causal_ml/manifest.json', 'reports/causal_ml/estimates.csv')
    manifest['input_sha256'] = {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in inputs}
    out = ROOT / 'reports/hidden_bias'
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.hidden-bias-', dir=out.parent) as tmp:
        stage = Path(tmp)
        for name, table in tables.items():
            table.to_csv(stage / f'{name}.csv', index=False)
        (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
        write_report(stage)
        for source in sorted(stage.iterdir()):
            target = out / source.name
            if not target.is_file() or source.read_bytes() != target.read_bytes():
                source.replace(target)


if __name__ == '__main__':
    main()
