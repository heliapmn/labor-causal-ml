"""Paired, source- and fold-stratified full-refit bootstrap for the primary gap estimates."""
import os

# Set before numerical libraries are imported by the main process or its workers.
for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from labor_causal_ml.data import FEATURES
from labor_causal_ml.estimators import att_score, crossfit
from run_causal_ml import models
from run_gap_inference import assemble_samples, load_model_config, published_results, ROOT


BOOTSTRAP_SEED = 438719
SOURCES = ('CPS1', 'PSID1')
COMPARISONS = (('CPS1', 'NSW'), ('PSID1', 'NSW'), ('PSID1', 'CPS1'))


def original_folds(d, config):
    splitter = StratifiedKFold(n_splits=config['n_splits'], shuffle=True, random_state=config['primary_seed'])
    folds = np.full(len(d), -1)
    for k, (_, held_out) in enumerate(splitter.split(np.zeros(len(d)), d)):
        folds[held_out] = k
    return folds


def resample_in_folds(folds, rng):
    """Output positions keep their fold. Every copy of an original row stays in its fold."""
    index = np.empty(len(folds), dtype=int)
    for fold in np.unique(folds):
        positions = np.flatnonzero(folds == fold)
        index[positions] = rng.choice(positions, len(positions), replace=True)
    return index


def prepare():
    config = load_model_config()
    trainees, controls, frames, sources = assemble_samples()
    arrays, folds = {}, {}
    for source in SOURCES:
        frame = frames[source]
        d = frame.treat.to_numpy()
        if not (np.all(d[:len(trainees)] == 1) and np.all(d[len(trainees):] == 0)):
            raise ValueError(f'Original treated rows must appear first in {source}')
        np.testing.assert_array_equal(frame.re78.to_numpy()[:len(trainees)], trainees)
        arrays[source] = (frame[FEATURES].to_numpy(), frame.re78.to_numpy(), d)
        folds[source] = original_folds(d, config)
    np.testing.assert_array_equal(folds['CPS1'][:len(trainees)], folds['PSID1'][:len(trainees)])
    np.testing.assert_array_equal(arrays['CPS1'][0][:len(trainees)], arrays['PSID1'][0][:len(trainees)])
    return (config, trainees, controls, arrays, folds), sources


def fit_draw(data, replicate):
    config, trainees, controls, arrays, folds = data
    seed = config['primary_seed']
    n_treated = len(trainees)
    rng = np.random.default_rng([BOOTSTRAP_SEED, replicate]) if replicate is not None else None
    if rng is None:
        treated_idx, experimental_idx = np.arange(n_treated), np.arange(len(controls))
    else:
        treated_idx = resample_in_folds(folds['CPS1'][:n_treated], rng)
        experimental_idx = rng.integers(len(controls), size=len(controls))
    effects = {'NSW': float(trainees[treated_idx].mean() - controls[experimental_idx].mean())}
    for source in SOURCES:
        x, y, d = arrays[source]
        control_folds = folds[source][n_treated:]
        comparison_idx = np.arange(len(control_folds)) if rng is None else resample_in_folds(control_folds, rng)
        index = np.concatenate((treated_idx, n_treated + comparison_idx))
        for learner in config['learners']:
            m, e, assigned, _ = crossfit(x[index], y[index], d[index], *models(learner, config, seed),
                                         config['n_splits'], seed)
            if not np.array_equal(assigned, folds[source][index]):
                raise RuntimeError(f'{source}: copies of one person crossed an original fold boundary')
            result, _ = att_score(y[index], d[index], m, e)
            effects[f'{source}_{learner}'] = result['estimate']
    return effects


def contrasts(effects, learner):
    by_source = {'NSW': effects['NSW'], **{s: effects[f'{s}_{learner}'] for s in SOURCES}}
    return {f'{a}-{b}': by_source[a] - by_source[b] for a, b in COMPARISONS}


def initialize_worker(data):
    global worker_data
    worker_data = data
    threadpool_limits(limits=1)
    warnings.simplefilter('error', ConvergenceWarning)


def bootstrap_draw(replicate):
    try:
        return {'replicate': replicate, 'error': '', **fit_draw(worker_data, replicate)}
    except (ValueError, FloatingPointError, RuntimeError, ConvergenceWarning, np.linalg.LinAlgError) as exc:
        return {'replicate': replicate, 'error': f'{type(exc).__name__}: {exc}'}


def make_report(summary, manifest):
    labels = {'ridge_logit': 'Ridge / logistic', 'boosting': 'Boosted trees'}
    gap_labels = {'CPS1-NSW': 'CPS − experiment', 'PSID1-NSW': 'PSID − experiment', 'PSID1-CPS1': 'PSID − CPS'}
    lines = ['# Sensitivity of the earnings gaps to refitting', '',
             f"We drew {manifest['replicates']} new samples from the original records and recalculated "
             f"all five estimates in each sample. {manifest['successful']} joint refits succeeded "
             f"and {manifest['failed']} failed. The table gives the observed gaps and the middle 95% "
             "of resampled gaps in 1978 earnings, expressed in 1982 US dollars.", '',
             '| Learner | Signed comparison | Observed gap ($) | Refit percentiles, 2.5% to 97.5% ($) |',
             '|---|---|---:|---:|']
    for row in summary:
        lines.append(f"| {labels[row['learner']]} | {gap_labels[row['contrast']]} | {row['observed_gap']:+,.0f} | "
                     f"{row['refit_percentile_2_5']:+,.0f} to {row['refit_percentile_97_5']:+,.0f} |")
    crossing = sum(r['refit_percentile_2_5'] <= 0 <= r['refit_percentile_97_5'] for r in summary)
    if manifest['successful'] >= 2:
        lines += ['', f'{crossing} of the six refit ranges include zero. '
                  'Use the simultaneous gap tests for the formal comparison across sources.']
    lines += ['', '## How the check works', '',
              'Each draw resamples the 185 NSW trainees once and uses those same people in every estimate. '
              'The 260 randomized controls, 15,992 CPS controls and 2,490 PSID controls are each redrawn independently. '
              'Sampling is with replacement, so a sampled person can appear several times. Trainees and survey controls '
              'stay inside their original cross-fitting folds. All copies of each record stay together. The NSW experimental '
              'controls enter only the difference in group means. Each observational model learns its preprocessing, '
              'earnings predictions and treatment probabilities afresh using the original specifications.', '',
              'A positive gap means the first source gives the larger earnings estimate. The ranges describe '
              'sensitivity to drawing different people and refitting each model on the primary split. Each range '
              'describes one comparison. Tail percentiles can move with the Monte Carlo seed. Source counts and '
              'fold counts are held fixed. This exercise assumes independent rows within source and independent '
              'control sources. Household and survey sampling designs, possible unmeasured differences and missing '
              'comparability are outside its scope.', '',
              '## Reproduction', '',
              'Run `python run_gap_refits.py` from the repository root. The default 399 replicates were chosen '
              'using runtime measurements before inspecting bootstrap effects. '
              'The bootstrap seed is 438719. All learners use the original primary split and model seed 20261214. '
              'The unresampled analysis must match each published estimate within $0.00001 before refitting begins.', '',
              'The machine-readable files contain the numeric ranges, all replicate-level estimates and gaps, and '
              'the original-estimate comparison with source and configuration information. '
              '[Summary](summary.csv) · [Refit draws](draws.csv) · [Run manifest](manifest.json) · '
              '[Joint gap tests](../report.md)', '']
    return '\n'.join(lines)


def validate_observed(data):
    config = data[0]
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter('error', ConvergenceWarning)
        observed = fit_draw(data, None)
    reference, benchmark = published_results()
    expected = {'NSW': benchmark}
    for source in SOURCES:
        for learner in config['learners']:
            expected[f'{source}_{learner}'] = reference[source, learner, config['primary_seed']]
    differences = {k: observed[k] - v for k, v in expected.items()}
    if max(map(abs, differences.values())) > 0.00001:
        raise ValueError(f'Unresampled estimates differ from published estimates: {differences}')
    return observed, differences


def run_draws(data, replicate_ids, workers):
    start = monotonic()
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize_worker, initargs=(data,)) as pool:
        for result in pool.map(bootstrap_draw, replicate_ids):
            rows.append(result)
            if len(rows) == workers or len(rows) % 25 == 0:
                print(f'{len(rows)}/{len(replicate_ids)} replicates reached at {monotonic()-start:.1f} seconds', flush=True)
    elapsed = monotonic() - start
    success = [r for r in rows if not r['error']]
    print(f'{len(success)} complete, {len(rows)-len(success)} failed, {elapsed:.1f} seconds', flush=True)
    return rows, elapsed


def write_results(rows, elapsed, workers, data, sources, observed, differences):
    config, trainees, controls, _, folds = data
    success = [r for r in rows if not r['error']]
    summary = []
    for learner in config['learners']:
        observed_gaps = contrasts(observed, learner)
        for row in success:
            for name, value in contrasts(row, learner).items():
                row[f'{learner}: {name}'] = value
        for name, point in observed_gaps.items():
            draws = [r[f'{learner}: {name}'] for r in success]
            lower, upper = np.quantile(draws, [.025, .975]) if len(draws) >= 2 else (np.nan, np.nan)
            summary.append({'learner': learner, 'contrast': name, 'observed_gap': point,
                            'successful_refits': len(draws), 'failed_refits': len(rows)-len(draws),
                            'refit_percentile_2_5': lower, 'refit_percentile_97_5': upper})
    hashes_for = ('run_gap_refits.py', 'run_gap_inference.py', 'run_causal_ml.py', 'configs/causal_ml.json',
                  'labor_causal_ml/data.py', 'labor_causal_ml/estimators.py', 'labor_causal_ml/psid_data.py')
    manifest = {
        'run_at_utc': datetime.now(timezone.utc).isoformat(), 'replicates': len(rows),
        'successful': len(success), 'failed': len(rows)-len(success), 'bootstrap_seed': BOOTSTRAP_SEED,
        'primary_split_seed': config['primary_seed'], 'workers': workers, 'threads_per_worker': 1,
        'bootstrap_seconds': elapsed, 'model_config': config, 'sample_sources': sources,
        'group_counts': {'trainees': len(trainees), 'experimental_controls': len(controls),
                         **{s: len(folds[s])-len(trainees) for s in SOURCES}},
        'unresampled_minus_published_dollars': differences, 'unresampled_effects': observed,
        'resampling': 'Each replicate uses NumPy default_rng([bootstrap_seed, replicate]), starting at replicate 0. '
                      'The same NSW trainee draw enters every estimate. NSW controls are sampled as one group. '
                      'CPS1 and PSID1 controls are sampled independently. Trainees and each survey sample '
                      'are sampled with replacement within their original folds. Source counts and fold sizes are fixed. '
                      'Row is the resampling unit. Each learner and its preprocessing are refit from scratch.',
        'percentiles': 'Empirical 2.5% and 97.5% quantiles across successful complete joint refits, linear interpolation. '
                       'Descriptive per-gap sensitivity ranges. No multiple-testing correction or coverage guarantee.',
        'versions': {p: version(p) for p in ['numpy', 'pandas', 'scipy', 'scikit-learn', 'threadpoolctl']},
        'code_sha256': {p: sha256((ROOT / p).read_bytes()).hexdigest() for p in hashes_for}}
    destination = ROOT / 'reports/gaps/refits'
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as tmp:
        stage = Path(tmp)
        pd.DataFrame(summary).to_csv(stage / 'summary.csv', index=False)
        pd.DataFrame(rows).to_csv(stage / 'draws.csv', index=False)
        (stage / 'report.md').write_text(make_report(summary, manifest))
        (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        for path in stage.iterdir():
            path.replace(destination / path.name)
    if len(success) < len(rows):
        raise SystemExit('Some joint refits failed. See draws.csv before interpreting the ranges.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replicates', type=int, default=399)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--pilot', action='store_true', help='Time one full batch and print counts only. Writes no output.')
    args = parser.parse_args()
    if args.replicates < 2 or args.workers < 1:
        parser.error('Need at least two resamples and a positive worker count.')
    if args.pilot:
        args.replicates = args.workers
    data, sources = prepare()
    observed, differences = validate_observed(data)
    print(f'Unresampled analysis verified. Running {args.replicates} paired refits on {args.workers} workers.', flush=True)
    rows, elapsed = run_draws(data, range(args.replicates), args.workers)
    if not args.pilot:
        write_results(rows, elapsed, args.workers, data, sources, observed, differences)


if __name__ == '__main__':
    main()
