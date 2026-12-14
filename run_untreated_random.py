"""Compare top-ten influence with random ten-person deletions on the primary split."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from labor_causal_ml.estimators import att_score, crossfit
from run_causal_ml import models
from run_gap_inference import load_model_config
from run_untreated import ROOT, assemble_samples


SEED = 2601978
DRAWS = 99
REMOVE = 10
SOURCE_INDEX = {'CPS1': 0, 'PSID1': 1}
PARENT = ROOT / 'reports/untreated'


def keep_random_controls(membership, sample, draw):
    rng = np.random.default_rng([SEED, SOURCE_INDEX[sample], draw])
    survey = np.flatnonzero(membership == 0)
    keep = np.ones(len(membership), dtype=bool)
    keep[rng.choice(survey, size=REMOVE, replace=False)] = False
    return keep


def prepare(config):
    frames, _, _ = assemble_samples()
    inputs, baseline = {}, {}
    seed = config['primary_seed']
    for sample, frame in frames.items():
        x = frame[config['covariates']].to_numpy()
        y = frame[config['outcome']].to_numpy()
        member = frame.nsw_control.to_numpy()
        for learner in config['learners']:
            m, e, folds, _ = crossfit(x, y, member, *models(learner, config, seed), config['n_splits'], seed)
            point, _ = att_score(y, member, m, e)
            baseline[sample, learner] = point['estimate']
        inputs[sample] = (x, y, member, folds)
    return inputs, baseline


def random_refits(sample, draw_ids, arrays, baseline, config):
    x, y, member, folds = arrays
    seed = config['primary_seed']
    rows = []
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter('error', ConvergenceWarning)
        for draw in draw_ids:
            keep = keep_random_controls(member, sample, draw)
            for learner in config['learners']:
                m, e, _, _ = crossfit(x[keep], y[keep], member[keep], *models(learner, config, seed),
                                      config['n_splits'], seed, fold_ids=folds[keep])
                point, _ = att_score(y[keep], member[keep], m, e)
                rows.append({'sample': sample, 'draw': draw, 'learner': learner, 'refit_estimate': point['estimate'],
                             'change_from_original': point['estimate'] - baseline[sample, learner]})
    return rows


def summarize(draws, targeted):
    summaries = []
    for (sample, learner), group in draws.groupby(['sample', 'learner'], sort=False):
        change = targeted.loc[(sample, learner), 'change_from_original']
        sizes = group.change_from_original.abs()
        summaries.append({
            'sample': sample, 'learner': learner, 'targeted_change': change,
            'median_random_abs_change': sizes.median(), 'p95_random_abs_change': sizes.quantile(.95),
            'random_as_large_as_targeted': int((sizes >= abs(change)).sum()), 'random_draws': len(group)})
    return pd.DataFrame(summaries)


def write_report(summary, path):
    models_text = {'ridge_logit': 'Regularized regression', 'boosting': 'Boosted trees'}
    lines = ['# What happens if we remove ten survey controls at random?', '',
             'We compared the effect of removing the ten highest-weighted controls with the effect of removing ten controls selected uniformly at random. Each change below is relative to the original earnings gap on the primary split, in 1982 US dollars.', '',
             '| Survey | Model | Change after top-ten removal | Median size of a random change | 95th percentile of random change sizes | Random changes at least as large as the top-ten change |',
             '|---|---|---:|---:|---:|---:|']
    for r in summary.itertuples():
        sign = '−' if r.targeted_change < 0 else '+'
        lines.append(f'| {r.sample} | {models_text[r.learner]} | {sign}${abs(r.targeted_change):,.0f} | ${r.median_random_abs_change:,.0f} | ${r.p95_random_abs_change:,.0f} | {r.random_as_large_as_targeted} of {r.random_draws} |')
    lines.extend(['', 'For each survey we drew 99 sets of ten distinct survey rows. Both learners used the same sets. Every refit retained all 260 NSW controls and kept each remaining survey control in its original fold. We refit the earnings and group-membership models from scratch. The same procedure was used for the highest-weighted controls.', '',
                  'The last three columns use the absolute dollar change so that increases and decreases both count as movement. The frequencies describe how these particular fitted models react to deleting observations. They depend on the random sets and carry Monte Carlo uncertainty.', '',
                  'Run `python run_untreated.py` followed by `python run_untreated_random.py` in the project environment to reproduce the comparison. [All random refits](draws.csv) · [Summary](summary.csv) · [Seeds and inputs](manifest.json) · [All three splits and ranked removals](../report.md)', ''])
    path.write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    primary_deletions = PARENT / 'deletions.csv'
    if not primary_deletions.is_file():
        parser.error('Run python run_untreated.py to generate the ranked deletions first.')
    targeted = pd.read_csv(primary_deletions).query('is_primary and removed == @REMOVE')
    targeted = targeted.set_index(['sample', 'learner'])
    config = load_model_config()
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter('error', ConvergenceWarning)
        data, baseline = prepare(config)
    for key, point in baseline.items():
        np.testing.assert_allclose(point, targeted.loc[key, 'original_estimate'], atol=1e-5, rtol=0)
    rows = []
    # Each task fits a short batch for one survey, avoiding transfer of data for every draw.
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(random_refits, sample, range(start, min(start + 5, DRAWS)), arrays, baseline, config)
                for sample, arrays in data.items() for start in range(0, DRAWS, 5)]
        for job in jobs:
            rows.extend(job.result())
    draws = pd.DataFrame(rows)
    summary = summarize(draws, targeted)
    inputs = ['run_untreated_random.py', 'run_untreated.py', 'run_causal_ml.py', 'labor_causal_ml/estimators.py',
              'configs/causal_ml.json', 'reports/untreated/deletions.csv']
    manifest = {'primary_split': config['primary_seed'], 'random_seed': SEED, 'survey_rng_indices': SOURCE_INDEX,
                'draws_per_survey': DRAWS, 'controls_removed': REMOVE, 'completed_refits': len(draws),
                'rng': 'NumPy default_rng([random_seed, survey_rng_index, zero_based_draw_id]), choice without replacement.',
                'reference': 'Compare the magnitude of the top-ten refit change with absolute random-deletion changes in the same survey and learner.',
                'input_sha256': {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in inputs}}
    output = PARENT / 'random'
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp)
        draws.to_csv(stage / 'draws.csv', index=False)
        summary.to_csv(stage / 'summary.csv', index=False)
        (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        write_report(summary, stage / 'report.md')
        for path in stage.iterdir():
            path.replace(output / path.name)
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
