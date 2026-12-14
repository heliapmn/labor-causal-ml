"""Compare randomized NSW controls with untreated CPS and PSID survey controls in 1978."""
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from itertools import combinations
import json
from math import comb
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from labor_causal_ml.data import load_source
from labor_causal_ml.estimators import att_score, crossfit, weight_diagnostics
from labor_causal_ml.psid_data import load_psid
from run_causal_ml import models
from run_gap_inference import load_model_config


ROOT = Path(__file__).resolve().parent


def assemble_samples():
    nsw, nsw_meta = load_source('nsw_mixtape')
    cps, cps_meta = load_source('cps_mixtape')
    psid, psid_meta = load_psid()
    target = nsw.loc[nsw.treat == 0].assign(nsw_control=1)
    samples, raw = {}, []
    for name, survey in [('CPS1', cps), ('PSID1', psid)]:
        if not survey.treat.eq(0).all():
            raise ValueError(f'{name} contains a training recipient')
        # Keep the actual treatment flag intact. Group membership is a separate column.
        samples[name] = pd.concat([target, survey.assign(nsw_control=0)], ignore_index=True)
        raw.append({'sample': name, 'n_nsw': len(target), 'n_survey': len(survey),
                    'nsw_mean': target.re78.mean(), 'survey_mean': survey.re78.mean(),
                    'raw_gap': target.re78.mean() - survey.re78.mean()})
    return samples, pd.DataFrame(raw), [nsw_meta, cps_meta, psid_meta]


def stratified_estimate(y, membership, m, e):
    estimate, influence = att_score(y, membership, m, e)
    # Each source's size is fixed. Add its within-source sampling variance.
    per_person = influence / len(y)
    variance = sum(len(group) * group.var(ddof=1) for group in
                   (per_person[membership == 1], per_person[membership == 0]))
    se = float(np.sqrt(variance))
    point = estimate['estimate']
    half_width = norm.isf(.025) * se
    return {'estimate': point, 'standard_error': se,
            'ci95_low': point - half_width, 'ci95_high': point + half_width}


def rank_survey_controls(membership, propensity):
    survey_rows = np.flatnonzero(membership == 0)
    odds = propensity[survey_rows] / (1 - propensity[survey_rows])
    return survey_rows[np.argsort(-odds, kind='stable')]


def fit_and_delete(frame, learner, config, seed, removals):
    x = frame[config['covariates']].to_numpy()
    y = frame[config['outcome']].to_numpy()
    membership = frame.nsw_control.to_numpy()
    reg, clf = models(learner, config, seed)
    splits = config['n_splits']
    m, e, folds, _ = crossfit(x, y, membership, reg, clf, splits, seed)
    baseline = stratified_estimate(y, membership, m, e)
    n_nsw = int(membership.sum())
    baseline.update(n_nsw=n_nsw, n_survey=len(frame) - n_nsw)
    diagnostics = weight_diagnostics(membership, e)
    for name in ('control_effective_sample_size', 'top_10_control_weight_share',
                 'largest_normalized_control_weight', 'control_weight_sum_over_treated_n'):
        baseline[name] = diagnostics[name]

    ranking = rank_survey_controls(membership, e)
    odds = e[ranking] / (1 - e[ranking])
    deletions, tie_results = [], []
    for count in removals:
        cutoff = odds[count - 1]
        above_cutoff, at_cutoff = ranking[odds > cutoff], ranking[odds == cutoff]
        slots = count - len(above_cutoff)
        n_choices = comb(len(at_cutoff), slots)
        # Stable ranking makes the first combination the original row-order tie break.
        for choice, tied in enumerate(combinations(at_cutoff, slots), start=1):
            keep = np.ones(len(y), dtype=bool)
            keep[np.concatenate((above_cutoff, tied))] = False
            refit_m, refit_e, refit_folds, _ = crossfit(
                x[keep], y[keep], membership[keep], reg, clf, splits, seed, fold_ids=folds[keep])
            if not np.array_equal(refit_folds, folds[keep]):
                raise RuntimeError('A retained row changed cross-fitting fold')
            refit, _ = att_score(y[keep], membership[keep], refit_m, refit_e)
            change = {'removed': count, 'refit_estimate': refit['estimate'],
                      'change_from_original': refit['estimate'] - baseline['estimate']}
            if n_choices > 1:
                tie_results.append({**change, 'cutoff_choice': choice, 'n_choices': n_choices})
            if choice == 1:
                fixed, _ = att_score(y[keep], membership[keep], m[keep], e[keep])
                deletions.append({
                    **change, 'original_estimate': baseline['estimate'],
                    'fixed_prediction_change': fixed['estimate'] - baseline['estimate'],
                    'removed_weight_share': odds[:count].sum() / odds.sum(),
                    'survey_rows_tied_at_cutoff': len(at_cutoff), 'removed_from_cutoff_tie': slots,
                })
    return baseline, deletions, set(ranking[:10]), tie_results


def run():
    config = load_model_config()
    removals = json.loads((ROOT / 'configs/reliability.json').read_text())['control_removals']
    samples, raw, sources = assemble_samples()
    estimates, deletions, recurrence, ties = [], [], [], []
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter('error', ConvergenceWarning)
        for sample, frame in samples.items():
            for learner in config['learners']:
                top_tens = []
                for seed in config['seeds']:
                    print(f'Fitting the untreated comparison for {sample}, {learner}, split {seed}', flush=True)
                    baseline, changes, top_ten, tied = fit_and_delete(frame, learner, config, seed, removals)
                    key = {'sample': sample, 'learner': learner, 'split_seed': seed,
                           'is_primary': seed == config['primary_seed']}
                    estimates.append({**key, **baseline})
                    deletions.extend({**key, **change} for change in changes)
                    ties.extend({**key, **alternative} for alternative in tied)
                    top_tens.append(top_ten)
                recurrence.append({'sample': sample, 'learner': learner, 'n_splits': len(top_tens),
                                   'unique_controls': len(set.union(*top_tens)),
                                   'common_to_all_splits': len(set.intersection(*top_tens))})
    outputs = {'estimates': pd.DataFrame(estimates), 'deletions': pd.DataFrame(deletions),
               'top_ten_recurrence': pd.DataFrame(recurrence), 'cutoff_ties': pd.DataFrame(ties),
               'raw_means': raw}
    return outputs, sources, config, removals


def main():
    from labor_causal_ml.untreated_report import write_report

    tables, sources, config, removals = run()
    inputs = ('run_untreated.py', 'run_gap_inference.py', 'run_causal_ml.py', 'configs/causal_ml.json',
              'configs/reliability.json', 'labor_causal_ml/data.py', 'labor_causal_ml/estimators.py',
              'labor_causal_ml/psid_data.py', 'labor_causal_ml/untreated_report.py')
    manifest = {
        'run_at_utc': datetime.now(timezone.utc).isoformat(), 'outcome': config['outcome'],
        'units': '1978 annual earnings in 1982 US dollars',
        'target': 'Mean earnings of 260 untreated NSW controls minus survey earnings adjusted to their covariates.',
        'membership': 'All actual treatment indicators equal zero. A separate NSW-control indicator is one '
                      'for the target sample and zero for the survey sample. All original trainees are excluded.',
        'counts': tables['raw_means'][['sample', 'n_nsw', 'n_survey']].to_dict('records'),
        'primary_seed': config['primary_seed'], 'config': config, 'sources': sources,
        'inference': 'Unnormalized cross-fitted doubly robust ATT score applied to source membership. '
                     'Conditional on source sizes, sum the empirical within-source variances of the '
                     'per-row influence contributions times the corresponding source counts. Pointwise '
                     '95% normal intervals assume independent people within and between target and survey. '
                     'There is no adjustment for multiple estimates or the original survey design. '
                     'The three splits reuse the same people.',
        'deletions': {'counts': removals,
                      'design': 'Rank original survey rows by descending held-out membership odds for each '
                                'source, split and learner. Resolve ties by original survey row order. '
                                'Delete the first k of that fixed ranking. When the cutoff splits an exact '
                                'tie, also refit every alternative subset of tied rows in cutoff_ties.csv. '
                                'Choice 1 uses the original row order. Refit both learners, including '
                                'preprocessing, preserving the original fold of each remaining row. '
                                'Also recompute the score after deletion holding original predictions fixed. '
                                'The share is the fraction of total original survey odds carried by the deleted rows. '
                                'Refits are descriptive sensitivities to data-dependent deletions.'},
        'python': platform.python_version(),
        'versions': {p: version(p) for p in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'threadpoolctl')},
        'input_sha256': {path: sha256((ROOT / path).read_bytes()).hexdigest() for path in inputs},
    }
    destination = ROOT / 'reports/untreated'
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.untreated-', dir=destination.parent) as temp:
        stage = Path(temp)
        for name, frame in tables.items():
            frame.to_csv(stage / f'{name}.csv', index=False)
        (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
        write_report(stage)
        for path in sorted(stage.iterdir()):
            target = destination / path.name
            if not target.is_file() or path.read_bytes() != target.read_bytes():
                path.replace(target)


if __name__ == '__main__':
    main()
