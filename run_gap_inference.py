"""Rebuild the published NSW, CPS1 and PSID1 estimates and test their paired gaps."""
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

from labor_causal_ml.data import FEATURES, load_source
from labor_causal_ml.estimators import crossfit
from labor_causal_ml.psid_data import load_psid
from run_causal_ml import models


ROOT = Path(__file__).resolve().parent
PUBLISHED = {'CPS1': 'reports/causal_ml/estimates.csv', 'PSID1': 'reports/psid/estimates.csv'}
MANIFESTS = ['reports/causal_ml/manifest.json', 'reports/psid/manifest.json']
MULTIPLIER_SEED = 20261214
MULTIPLIER_DRAWS = 100_000
ALPHA = 0.05
REPRODUCTION_TOLERANCE = 1e-5  # US dollars


def load_model_config():
    config = json.loads((ROOT / 'configs/causal_ml.json').read_text())
    if config['covariates'] != FEATURES or config['outcome'] != 're78':
        raise ValueError('Gap inference requires the published feature and outcome definitions.')
    for path in MANIFESTS:
        if json.loads((ROOT / path).read_text())['config'] != config:
            raise ValueError(f'The model configuration differs from the one recorded in {path}.')
    return config


def assemble_samples():
    nsw, nsw_meta = load_source('nsw_mixtape')
    cps, cps_meta = load_source('cps_mixtape')
    psid, psid_meta = load_psid()
    trainees = nsw.loc[nsw.treat == 1]
    randomized_controls = nsw.loc[nsw.treat == 0]
    # The very same ordered NSW frame starts both estimation samples. No matching
    # on earnings or demographic profiles: distinct people can have identical rows.
    observational = {
        name: pd.concat([trainees, controls], ignore_index=True)
        for name, controls in [('CPS1', cps), ('PSID1', psid)]
    }
    return (trainees.re78.to_numpy(), randomized_controls.re78.to_numpy(), observational,
            [nsw_meta, cps_meta, psid_meta])


def fit_predictions(samples, config, seed):
    inputs = {}
    for name, frame in samples.items():
        x = frame[FEATURES].to_numpy()
        d = frame.treat.to_numpy()
        y = frame.re78.to_numpy()
        for learner in config['learners']:
            outcome_model, propensity_model = models(learner, config, seed)
            m0, e, _, _ = crossfit(x, y, d, outcome_model, propensity_model, config['n_splits'], seed)
            inputs[name, learner] = {'y': y, 'd': d, 'm0': m0, 'e': e}
    return inputs


def published_results():
    effects = {}
    for sample, path in PUBLISHED.items():
        table = pd.read_csv(ROOT / path)
        for row in table.loc[table.method == 'DR ATT'].itertuples():
            effects[sample, row.learner, row.seed] = row.estimate
    benchmark = json.loads((ROOT / 'reports/benchmark.json').read_text())['estimate']
    return effects, benchmark


def validate_reproduction(table, references, benchmark, seed):
    table = table.copy()
    table['published_estimate'] = [
        benchmark if row.sample == 'NSW' else references[row.sample, row.learner, seed]
        for row in table.itertuples()
    ]
    np.testing.assert_allclose(table.estimate, table.published_estimate, rtol=0, atol=REPRODUCTION_TOLERANCE,
                               err_msg=f'Point estimates differ from the published results for split {seed}.')
    table['reproduction_difference'] = table.estimate - table.published_estimate
    return table


def tidy_covariance(matrix):
    matrix = matrix.rename_axis(index='row', columns='column')
    return matrix.stack().rename('covariance').reset_index()


def run():
    from labor_causal_ml.gap_inference import gap_inference

    config = load_model_config()
    treated_y, experiment_y, samples, sources = assemble_samples()
    references, benchmark = published_results()
    outputs = {key: [] for key in ('estimates', 'contrasts', 'estimator_covariance',
                                    'contrast_covariance', 'variance_components')}
    inference_by_split = {}
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter('error', ConvergenceWarning)
        for seed in config['seeds']:
            print(f'Rebuilding held-out CPS and PSID predictions for split {seed}', flush=True)
            inputs = fit_predictions(samples, config, seed)
            result = gap_inference(treated_y, experiment_y, inputs, seed=MULTIPLIER_SEED,
                                   draws=MULTIPLIER_DRAWS, alpha=ALPHA)
            result['estimates'] = validate_reproduction(result['estimates'], references, benchmark, seed)
            inference_by_split[str(seed)] = {
                **result['metadata'],
                'global_max_test_p_value': float(result['contrasts'].p_value_fwer.min()),
            }
            for key, tables in outputs.items():
                table = tidy_covariance(result[key]) if key.endswith('_covariance') else result[key].copy()
                table.insert(0, 'is_primary', seed == config['primary_seed'])
                table.insert(0, 'split_seed', seed)
                tables.append(table)

    hashes_for = [
        'run_gap_inference.py', 'run_causal_ml.py', 'labor_causal_ml/data.py',
        'labor_causal_ml/estimators.py', 'labor_causal_ml/psid_data.py',
        'labor_causal_ml/gap_inference.py', 'labor_causal_ml/gap_report.py',
        'configs/causal_ml.json', 'reports/benchmark.json', *MANIFESTS, *PUBLISHED.values(),
    ]
    all_tables = {key: pd.concat(tables, ignore_index=True) for key, tables in outputs.items()}
    manifest = {
        'run_at_utc': datetime.now(timezone.utc).isoformat(), 'target': 'differences between estimates of the NSW trainee ATT',
        'primary_seed': config['primary_seed'], 'model_config': config, 'sources': sources,
        'split_policy': 'Primary prespecified split for inference; other splits are descriptive sensitivity checks. Familywise adjustment is across six contrasts within each split.',
        'inference_by_split': inference_by_split, 'multiplier_seed': MULTIPLIER_SEED, 'draws': MULTIPLIER_DRAWS,
        'alpha': ALPHA, 'reproduction_tolerance_dollars': REPRODUCTION_TOLERANCE,
        'max_abs_reproduction_difference_dollars': float(all_tables['estimates'].reproduction_difference.abs().max()),
        'arm_counts': {'NSW_trainees': len(treated_y), 'NSW_controls': len(experiment_y),
                       **{source: int((frame.treat == 0).sum()) for source, frame in samples.items()}},
        'python': platform.python_version(),
        'versions': {p: version(p) for p in ['numpy', 'pandas', 'scipy', 'scikit-learn', 'threadpoolctl']},
        'input_sha256': {path: sha256((ROOT / path).read_bytes()).hexdigest() for path in hashes_for},
    }
    return all_tables, manifest


def main():
    from labor_causal_ml.gap_report import write_report

    tables, manifest = run()
    destination = ROOT / 'reports/gaps'
    destination.mkdir(parents=True, exist_ok=True)
    # Stage all outputs and render the report before replacing any existing results.
    with TemporaryDirectory(prefix='.gaps-', dir=destination.parent) as temp:
        staging = Path(temp)
        for name, frame in tables.items():
            frame.to_csv(staging / f'{name}.csv', index=False)
        (staging / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
        write_report(staging)
        for path in sorted(staging.iterdir()):
            path.replace(destination / path.name)
    print(tables['contrasts'].loc[tables['contrasts'].is_primary].to_string(index=False))


if __name__ == '__main__':
    main()
