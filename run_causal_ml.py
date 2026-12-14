"""Run the CPS observational ATT comparison and all prespecified split checks."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.cache/matplotlib'))
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import platform
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
from benchmark import contrast
from labor_causal_ml.data import load_source, FEATURES
from labor_causal_ml.estimators import crossfit, att_score, weight_diagnostics


def models(name, config, seed):
    if name == 'ridge_logit':
        return (make_pipeline(StandardScaler(), Ridge(alpha=config['ridge_alpha'])),
                make_pipeline(StandardScaler(), LogisticRegression(C=config['logistic_C'], max_iter=5000)))
    if name != 'boosting':
        raise ValueError(f'Unknown learner {name}')
    settings = {key: config['boosting_'+key] for key in
                ['max_iter', 'max_leaf_nodes', 'min_samples_leaf', 'learning_rate', 'l2_regularization']}
    settings.update(early_stopping=False, random_state=seed)
    return HistGradientBoostingRegressor(**settings), HistGradientBoostingClassifier(**settings)


def balance_table(frame, e, learner):
    treated, controls = frame[frame.treat == 1], frame[frame.treat == 0]
    w = e[frame.treat.to_numpy() == 0]/(1-e[frame.treat.to_numpy() == 0])
    rows = []
    for key in FEATURES:
        scale = np.sqrt((treated[key].var(ddof=1)+controls[key].var(ddof=1))/2)
        tmean, cmean = treated[key].mean(), controls[key].mean()
        weighted = np.average(controls[key], weights=w)
        rows.append({'learner': learner, 'covariate': key, 'treated_mean': tmean,
                     'control_mean': cmean, 'weighted_control_mean': weighted,
                     'unweighted_smd': (tmean-cmean)/scale,
                     'weighted_smd': (tmean-weighted)/scale})
    return rows


def figures(results, balance, primary, benchmark, destination):
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    selected = results[(results.method == 'DR ATT') & (results.seed == primary)]
    labels = ['Experimental benchmark'] + selected.learner.tolist()
    estimates = [benchmark['estimate']] + selected.estimate.tolist()
    errors = [1.959963984540054*benchmark['standard_error']] + (1.959963984540054*selected.standard_error).tolist()
    fig, ax = plt.subplots(figsize=(9, 4.7))
    ax.errorbar(estimates, range(len(labels)), xerr=errors, fmt='o', capsize=5, color='#176b87')
    ax.set_yticks(range(len(labels)), labels)
    ax.axvline(0, color='#777777', linestyle='--', linewidth=1)
    ax.invert_yaxis()
    ax.set_xlabel('Estimated effect on 1978 earnings (historical dollars)')
    ax.set_title('Experimental benchmark and observational DR estimates', loc='left', fontweight='bold')
    fig.text(.02, .02, 'Approximate 95% intervals; observational identification and overlap are assumptions.\nShared treated sample: these are not independent estimates or a test of the gaps.', fontsize=9)
    fig.tight_layout(rect=(0, .13, 1, 1))
    fig.savefig(destination/'effects.png', dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    baseline = balance[balance.learner == balance.learner.iloc[0]]
    ax.scatter(abs(baseline.unweighted_smd), range(len(FEATURES)), label='Before weighting', marker='x', color='#777777')
    for name, group in balance.groupby('learner', sort=False):
        ax.scatter(abs(group.weighted_smd), range(len(FEATURES)), label=name, alpha=.8)
    ax.set_yticks(range(len(FEATURES)), FEATURES)
    ax.axvline(.1, color='#aaaaaa', linestyle=':', label='0.1 reference (not a validity test)')
    ax.set_xlabel('Absolute standardized mean difference')
    ax.set_title('Do weighted controls resemble training participants?', loc='left', fontweight='bold')
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(destination/'balance.png', dpi=180)
    plt.close(fig)


def make_report(results, diagnostics, sensitivity, benchmark, config):
    primary = results[results.seed == config['primary_seed']]
    lines = ['# Cross-fitted causal ML: NSW training participants versus CPS controls', '',
             'This is the first observational analysis, not a completed causal identification study.', '',
             '## What we did', '',
             'We compared the same 185 NSW training participants with 15,992 CPS controls. The 260 experimental controls were excluded from all observational fitting and used only for the benchmark. Inputs were age, education, historical race/ethnicity indicators, marital status, no-degree status, and 1974/1975 earnings. The outcome was 1978 real earnings.', '',
             'Each person received predictions from models trained without that row. Outcome regressions used only training-fold controls; propensity models used both groups. The target is the ATT for the NSW-treated population, not the ATE of the combined sample.', '',
             '## Results for the prespecified primary split', '',
             '| Learners | Estimator | Estimate ($) | Approximate 95% interval ($) |',
             '|---|---|---:|---|',
             f"| — | Experimental benchmark | {benchmark['estimate']:,.0f} | [{benchmark['ci95_low']:,.0f}, {benchmark['ci95_high']:,.0f}] |"]
    for row in primary.itertuples():
        interval = f'[{row.ci95_low:,.0f}, {row.ci95_high:,.0f}]' if np.isfinite(row.ci95_low) else 'Not computed'
        lines.append(f'| {row.learner} | {row.method} | {row.estimate:,.0f} | {interval} |')
    lines += ['', 'Outcome-only and normalized IPW estimates are diagnostic baselines. Their uncertainty was not estimated; we do not attach naive standard errors that ignore model fitting.', '',
              '![Effect estimates](effects.png)', '', '## Reliability checks', '',
              '| Learners | Effective control sample size | Largest control weight share | Sum of weights / treated count |',
              '|---|---:|---:|---:|']
    for row in diagnostics[diagnostics.seed == config['primary_seed']].itertuples():
        lines.append(f'| {row.learner} | {row.control_effective_sample_size:,.1f} | {row.largest_normalized_control_weight:.1%} | {row.control_weight_sum_over_treated_n:.2f} |')
    lines += ['', 'A large original control sample can still have a much smaller effective sample after weighting. Extreme weights and remaining covariate imbalance weaken confidence in observational comparisons. Weight sums far from the treated count indicate finite-sample instability or poor calibration. These diagnostics cannot establish exchangeability.', '',
              '![Balance before and after weighting](balance.png)', '', '## Sensitivity to the sample split', '',
              '| Learners | Lowest DR estimate ($) | Highest DR estimate ($) |', '|---|---:|---:|']
    for name, group in results[results.method == 'DR ATT'].groupby('learner', sort=False):
        lines.append(f'| {name} | {group.estimate.min():,.0f} | {group.estimate.max():,.0f} |')
    lines += ['', 'All three seeds are reported in `estimates.csv`; none was selected for closeness to the benchmark. This range describes sensitivity to splitting, not a confidence interval. The primary interval is for the prespecified first split; no repeated-split pooled interval is claimed.', '',
              '## Propensity-cap sensitivity', '',
              'The main estimator does not clip propensities. The separate sensitivity analysis caps propensities at 0.95 and 0.99 using the same held-out predictions. This can introduce bias and does not repair absent overlap. No people are removed and no new target population is defined.', '',
              '| Learners | Upper cap | Changed control weights | ATT ($) |', '|---|---:|---:|---:|']
    for row in sensitivity[sensitivity.seed == config['primary_seed']].itertuples():
        lines.append(f'| {row.learner} | {row.upper_cap} | {row.changed_controls} | {row.estimate:,.0f} |')
    if int(sensitivity.changed_controls.sum()) == 0:
        lines += ['', 'Neither cap changed any control weight in these runs. This sensitivity check was inactive and provides no additional evidence of robustness to influential observations.']
    lines += ['', '## How to interpret these results', '',
              'The raw observational difference combines treatment effects and selection differences. The adjusted estimates rely on comparable controls and on the recorded characteristics being sufficient to remove selection bias. Unrecorded motivation, health, local labor conditions, or selection into the comparison source can violate that assumption.', '',
              'The DR intervals use the centered ATT influence function and an iid-mixture, asymptotic approximation. They require adequate nuisance estimation and overlap; they are provisional in this small treated sample and are not survey-design-based CPS intervals. The historical comparison data do not include survey design information for this analysis. Correct code does not establish that the identifying assumptions hold.', '',
              'The experimental estimate is itself uncertain. Because estimates share the 185 treated people, their differences are correlated. We report no significance test or confidence interval for the gap, and do not call the gap measured bias. Apparent benchmark agreement does not prove validity.', '',
              '## Reproduction and sources', '',
              'Run `python run_causal_ml.py` in the documented environment. `configs/causal_ml.json` fixes the learners, five folds, three seeds, and cap sensitivities before the empirical run. No model or hyperparameter selection used the experimental benchmark. All settings and input/code checksums are saved in `manifest.json`.', '',
              '- [CPS comparison data documentation](https://vincentarelbundock.github.io/Rdatasets/doc/causaldata/cps_mixtape.html).',
              '- [NSW data documentation](https://vincentarelbundock.github.io/Rdatasets/doc/causaldata/nsw_mixtape.html).',
              '- [DoubleML ATT score documentation](https://docs.doubleml.org/stable/guide/scores.html#binary-interactive-regression-model-irm).',
              '- [Chernozhukov et al. (2018)](https://academic.oup.com/ectj/article/21/1/C1/5056401).', '',
              'Raw data and individual predictions are excluded from Git. Identical numeric rows are retained because there are no verified person identifiers with which to establish duplicate people. Cross-fitting is at row level; unidentified repeated people, if present, would require grouped splitting.', '',
              'Next research steps: extend to PSID, review historical sample construction and causal assumptions, and conduct a larger simulation study of bias and coverage. The included deterministic and simulated checks validate implementation; they are not that full research study.', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/causal_ml.json')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if config['covariates'] != FEATURES or config['outcome'] != 're78':
        raise ValueError('This protocol requires the eight baseline features and re78 outcome')
    if config['primary_seed'] not in config['seeds']:
        raise ValueError('Primary seed must be in the configured seeds')
    nsw, nsw_meta = load_source('nsw_mixtape')
    cps, cps_meta = load_source('cps_mixtape')
    frame = pd.concat([nsw[nsw.treat == 1], cps], ignore_index=True)
    x, y, d = frame[FEATURES].to_numpy(), frame.re78.to_numpy(), frame.treat.to_numpy()
    benchmark = contrast(nsw.loc[nsw.treat == 1, 're78'].tolist(), nsw.loc[nsw.treat == 0, 're78'].tolist())
    destination = ROOT/'reports/causal_ml'
    destination.mkdir(parents=True, exist_ok=True)
    private = ROOT/'data/processed'
    private.mkdir(parents=True, exist_ok=True)
    rows, diagnostics, balance, sensitivity, fold_audit = [], [], [], [], []
    raw = contrast(y[d == 1].tolist(), y[d == 0].tolist())
    rows.append({'learner': 'none', 'method': 'Raw observational difference', 'seed': config['primary_seed'], **raw})
    for name in config['learners']:
        for seed in config['seeds']:
            print(f'Fitting {name}, seed {seed}', flush=True)
            reg, clf = models(name, config, seed)
            with warnings.catch_warnings(), threadpool_limits(limits=1):
                warnings.simplefilter('error', ConvergenceWarning)
                m0, e, folds, audit = crossfit(x, y, d, reg, clf, config['n_splits'], seed)
            result, _ = att_score(y, d, m0, e)
            rows.append({'learner': name, 'method': 'DR ATT', 'seed': seed, **result})
            odds = e[d == 0]/(1-e[d == 0])
            for method, estimate in [('Outcome regression ATT', np.mean(y[d == 1]-m0[d == 1])),
                                     ('Normalized IPW ATT', y[d == 1].mean()-np.average(y[d == 0], weights=odds))]:
                rows.append({'learner': name, 'method': method, 'seed': seed, 'estimate': estimate,
                             'standard_error': np.nan, 'ci95_low': np.nan, 'ci95_high': np.nan})
            diagnostics.append({'learner': name, 'seed': seed, **weight_diagnostics(d, e)})
            fold_audit.extend({'learner': name, 'seed': seed, **a} for a in audit)
            if seed == config['primary_seed']:
                balance.extend(balance_table(frame, e, name))
            for cap in config['propensity_upper_caps']:
                capped, _ = att_score(y, d, m0, np.minimum(e, cap))
                sensitivity.append({'learner': name, 'seed': seed, 'upper_cap': cap,
                                    'changed_controls': int(np.sum((d == 0) & (e > cap))),
                                    'estimate': capped['estimate']})
            pd.DataFrame({'row': np.arange(len(y)), 'fold': folds, 'treat': d, 'm0': m0, 'e': e}).to_csv(private/f'predictions_{name}_{seed}.csv', index=False)
    results, diagnostic_frame, balance_frame, sensitivity_frame = map(pd.DataFrame, (rows, diagnostics, balance, sensitivity))
    for filename, table in [('estimates', results), ('diagnostics', diagnostic_frame), ('balance', balance_frame), ('cap_sensitivity', sensitivity_frame), ('fold_audit', pd.DataFrame(fold_audit))]:
        table.to_csv(destination/f'{filename}.csv', index=False)
    figures(results, balance_frame, config['primary_seed'], benchmark, destination)
    (destination/'report.md').write_text(make_report(results, diagnostic_frame, sensitivity_frame, benchmark, config))
    code_paths = ['run_causal_ml.py', 'benchmark.py', 'labor_causal_ml/data.py', 'labor_causal_ml/estimators.py', 'configs/causal_ml.json']
    manifest = {'run_at_utc': datetime.now(timezone.utc).isoformat(), 'python': platform.python_version(),
                'sources': [nsw_meta, cps_meta], 'config': config, 'benchmark': benchmark,
                'versions': {p: importlib.metadata.version(p) for p in ['numpy', 'pandas', 'scipy', 'scikit-learn', 'matplotlib']},
                'code_sha256': {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in code_paths}}
    (destination/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(results[results.seed == config['primary_seed']].to_string(index=False))


if __name__ == '__main__':
    main()
