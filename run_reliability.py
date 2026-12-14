"""Known-truth simulation and exploratory empirical weight-influence checks."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.cache/matplotlib'))
os.environ.setdefault('LOKY_MAX_CPU_COUNT', '1')
import argparse
import hashlib
import json
import time
import warnings
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
from labor_causal_ml.estimators import crossfit, att_score, weight_diagnostics
from labor_causal_ml.data import load_source, FEATURES
from labor_causal_ml.simulation import generate, summarize
from run_causal_ml import models


def empirical(config, model_config):
    nsw, _ = load_source('nsw_mixtape'); cps, _ = load_source('cps_mixtape')
    frame = pd.concat([nsw[nsw.treat == 1], cps], ignore_index=True)
    x, y, d = frame[FEATURES].to_numpy(), frame.re78.to_numpy(), frame.treat.to_numpy()
    seed = model_config['primary_seed']; rows = []
    for learner in config['learners']:
        reg, clf = models(learner, model_config, seed)
        m, e, _, _ = crossfit(x, y, d, reg, clf, model_config['n_splits'], seed)
        original, _ = att_score(y, d, m, e)
        rows.append({'learner': learner, 'check': 'original', 'setting': 0,
                     'estimate': original['estimate'], 'change_from_original': 0., 'controls_changed': 0})
        controls = np.flatnonzero(d == 0)
        odds = e[controls]/(1-e[controls])
        ranking = controls[np.argsort(-odds, kind='stable')]
        for k in config['control_removals']:
            keep = np.ones(len(d), dtype=bool); keep[ranking[:k]] = False
            # Fully refit both nuisance models; ranking used weights, not outcomes.
            new_m, new_e, _, _ = crossfit(x[keep], y[keep], d[keep], reg, clf, model_config['n_splits'], seed)
            result, _ = att_score(y[keep], d[keep], new_m, new_e)
            rows.append({'learner': learner, 'check': 'remove_top_controls_and_refit', 'setting': k,
                         'estimate': result['estimate'], 'change_from_original': result['estimate']-original['estimate'],
                         'controls_changed': k})
        for cap in config['odds_caps']:
            changed_e = e.copy()
            changed_e[controls] = np.minimum(e[controls], cap/(1+cap))
            result, _ = att_score(y, d, m, changed_e)
            rows.append({'learner': learner, 'check': 'cap_control_odds_no_refit', 'setting': cap,
                         'estimate': result['estimate'], 'change_from_original': result['estimate']-original['estimate'],
                         'controls_changed': int((odds > cap).sum())})
    return pd.DataFrame(rows)


def simulate(config, model_config, destination):
    rows = []
    for scenario in config['scenarios']:
        for rep in range(config['replications']):
            seed = config['base_seed']+rep
            x, y, d, truth = generate(scenario, config['sample_size'], seed, config['true_att'])
            for learner in config['learners']:
                start = time.perf_counter()
                record = {'scenario': scenario, 'replication': rep, 'seed': seed, 'learner': learner,
                          'true_att': truth['true_att'], 'treated_n': int(d.sum()), 'status': 'failed', 'error': ''}
                try:
                    reg, clf = models(learner, model_config, seed)
                    with warnings.catch_warnings():
                        warnings.simplefilter('error', ConvergenceWarning)
                        m, e, _, _ = crossfit(x, y, d, reg, clf, model_config['n_splits'], seed)
                    result, _ = att_score(y, d, m, e)
                    if not np.isfinite(list(result.values())).all():
                        raise ValueError('Nonfinite estimator output')
                    record.update(result)
                    record.update(status='ok', covered=int(result['ci95_low'] <= truth['true_att'] <= result['ci95_high']),
                                  ess=weight_diagnostics(d, e)['control_effective_sample_size'])
                except (ValueError, RuntimeError, FloatingPointError, ConvergenceWarning) as exc:
                    record['error'] = str(exc)
                    for key in ['estimate', 'standard_error', 'ci95_low', 'ci95_high', 'covered', 'ess']:
                        record[key] = np.nan
                record['seconds'] = time.perf_counter()-start
                rows.append(record)
            if (rep+1) % 10 == 0 or rep+1 == config['replications']:
                print(f'{scenario}: {rep+1}/{config["replications"]} replications', flush=True)
                pd.DataFrame(rows).to_csv(destination/'simulation_runs.csv', index=False)
    return pd.DataFrame(rows)


def plot(summary, destination):
    scenarios = list(dict.fromkeys(summary.scenario))
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    colors = ['#176b87', '#d9822b']
    for j, (learner, group) in enumerate(summary.groupby('learner', sort=False)):
        group = group.set_index('scenario').loc[scenarios]
        pos = np.arange(len(scenarios)) + (j-.5)*.16
        axes[0].errorbar(group.bias, pos, xerr=1.96*group.bias_mcse, fmt='o', label=learner, color=colors[j], capsize=3)
        axes[1].errorbar(100*group.coverage, pos, xerr=np.maximum(0, 100*np.vstack([group.coverage-group.coverage_wilson_low, group.coverage_wilson_high-group.coverage])), fmt='o', color=colors[j], capsize=3)
    for ax in axes:
        ax.set_yticks(range(len(scenarios)), [s.replace('_', ' ') for s in scenarios]); ax.invert_yaxis()
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].axvline(0, color='#888888', linestyle='--'); axes[0].set_xlabel('Mean error (true effect = 2 units)')
    axes[1].axvline(95, color='#888888', linestyle='--'); axes[1].set_xlabel('95% interval coverage (%)'); axes[1].set_xlim(-5,105)
    axes[0].legend(loc='best', fontsize=9)
    fig.suptitle('Reliability depends on the data-generating process', fontweight='bold')
    fig.text(.02,.015,'Bias bars: ±1.96 MCSE; coverage bars: 95% Wilson binomial intervals. 100 replications per design.\nSimulation outcome units are not dollars. These designs do not validate the historical application.',fontsize=9)
    fig.tight_layout(rect=(0,.12,1,.95));fig.savefig(destination/'simulation.png',dpi=180);plt.close(fig)


def report(summary, empirical_table, config):
    lines=['# Reliability study: what survives stress testing?', '',
           'This diagnostic study checks estimator behavior in known-truth simulations and explores influential controls in the historical application. It cannot certify the causal validity of the NSW–CPS comparison.', '',
           '## Main finding', '',
           'Reliability depends on the assumptions and on how well these specific fixed learner settings estimate the helper models. A close match to the experimental benchmark is not sufficient. The simulations below assess the current implementation; they do not establish that all linear models or all boosted trees will perform this way.', '',
           '## Simulation results', '',
           f'We generated {config["replications"]} independent datasets per scenario, each with {config["sample_size"]} people and a known constant treatment effect of {config["true_att"]} outcome units. Both learner pairs used the existing five-fold estimator and fixed settings. The same generated dataset was used for both learners. Units here are synthetic outcome units, not dollars.', '',
           '| Scenario | Learners | Bias | RMSE | 95% interval coverage | Coverage MCSE | Failures |',
           '|---|---|---:|---:|---:|---:|---:|']
    for r in summary.itertuples():
        lines.append(f'| {r.scenario} | {r.learner} | {r.bias:.3f} | {r.rmse:.3f} | {r.coverage:.0%} | {100*r.coverage_mcse:.1f} pp | {r.failures}/{r.attempted} |')
    linear = summary[summary.scenario == 'linear'].set_index('learner')
    nonlinear = summary[summary.scenario == 'nonlinear'].set_index('learner')
    removed = empirical_table[empirical_table.check == 'remove_top_controls_and_refit']
    lines += ['', '## Plain-language findings', '',
              f"In the straightforward linear scenario, intervals covered the known effect in {linear.loc['ridge_logit', 'coverage']:.0%} of regularized-model runs and {linear.loc['boosting', 'coverage']:.0%} of boosted-tree runs. In the nonlinear scenario, coverage fell to {nonlinear.loc['ridge_logit', 'coverage']:.0%} and {nonlinear.loc['boosting', 'coverage']:.0%}, respectively. These are results for our fixed settings and designs, not claims about every possible implementation.", '']
    for name, group in removed.groupby('learner', sort=False):
        lines.append(f"For {name}, the estimates after removing and refitting without 1, 5 or 10 highly weighted controls range from ${group.estimate.min():,.0f} to ${group.estimate.max():,.0f}. These are sensitivity results, not a confidence interval.")
    lines += ['', 'The historical estimate remains provisional. Agreement with the experimental benchmark in one specification did not establish general reliability.', '']
    lines += ['', '**Bias** is average estimate minus the known effect. **RMSE** measures overall estimation error. **Coverage** is the fraction of intervals containing the known effect; nominal 95% intervals should cover in about 95% of repeated datasets when their conditions hold. MCSE measures simulation noise, not uncertainty in the historical estimate. At 95% coverage, 100 replications give about 2.2 percentage points MCSE.', '',
              'Bias, RMSE and coverage summarize successful runs; failures are reported explicitly and `simulation_summary.csv` also includes the covered fraction across all attempted runs. No failed run is silently discarded. The summary CSV also reports Wilson binomial confidence limits for coverage and an approximate delta-method RMSE MCSE. Coverage MCSE uses the binomial approximation and can be zero at observed 0% or 100% coverage; this does not imply the true coverage is known exactly.', '',
              '![Simulation reliability](simulation.png)', '', '## What each scenario tests', '',
              '- **linear:** linear untreated earnings and a logistic treatment model, with observed confounders and moderate overlap.',
              '- **nonlinear:** nonlinear outcome and treatment relationships; linear models are misspecified.',
              '- **weak_overlap:** the nonlinear design with three times stronger treatment selection on observed variables, reducing comparable controls.',
              '- **hidden_confounding:** the linear design plus an unobserved variable affecting both treatment and earnings. Neither learner receives that variable.', '',
              'Exact equations and random seeds are in `labor_causal_ml/simulation.py` and `configs/reliability.json`. All potential outcomes differ by exactly 2, so population and sample ATT coincide. The simulations have a different control-to-treated ratio and covariate distribution from the historical application; they are stress tests, not calibrated evidence about its coverage. A larger study should vary sample size, treatment prevalence and effect heterogeneity.', '',
              '## Historical-data sensitivity', '',
              'These exploratory checks were chosen after seeing weight concentration in the first analysis. We remove the 1, 5 or 10 controls with the largest original propensity odds and **refit both models**, retaining all training participants. Ranking uses weights, not outcomes. Removing controls changes the available comparison sample and also the fold allocation; the result measures combined sensitivity, not a pure leave-one-out influence function or a corrected causal estimate.', '',
              '| Learners | Controls removed and models refit | Estimate ($) | Change from original ($) |', '|---|---:|---:|---:|']
    for r in empirical_table[empirical_table.check.isin(['original','remove_top_controls_and_refit'])].itertuples():
        lines.append(f'| {r.learner} | {int(r.setting)} | {r.estimate:,.0f} | {r.change_from_original:+,.0f} |')
    lines += ['', 'We separately cap control odds weights at 1, 2 and 5, keeping the original held-out outcome predictions. These stronger caps are exploratory because the earlier 0.95/0.99 propensity caps changed no weights. Capping may introduce bias and cannot repair unobserved confounding. Sensitivity estimates are not assigned nominal confidence intervals.', '',
              '| Learners | Odds cap | Controls affected | Estimate ($) | Change ($) |', '|---|---:|---:|---:|---:|']
    for r in empirical_table[empirical_table.check == 'cap_control_odds_no_refit'].itertuples():
        lines.append(f'| {r.learner} | {r.setting:g} | {r.controls_changed} | {r.estimate:,.0f} | {r.change_from_original:+,.0f} |')
    lines += ['', '## What this establishes', '',
              'A small benchmark gap is not a reliability guarantee. Use simulation coverage to judge how the interval procedure behaves under the stated designs, and empirical perturbations to judge dependence on selected controls. Neither check rules out unobserved confounding in the real data. We do not select a winning learner based on agreement with the experiment.', '',
              'Formal inference for the experimental-versus-observational gap remains unfinished: the estimates share treated participants and their errors are correlated. External comparison samples (such as PSID), original design review, and broader simulations remain necessary before stronger research claims.', '',
              '## Reproduce', '',
              'Run `python run_reliability.py` after installing the project requirements. Outputs include every simulation run, failures, summary statistics, empirical sensitivity results, a figure, and a manifest with settings, versions and code/input hashes. A `--pilot` option runs two replications per scenario into a separate directory and never overwrites the full report.', '',
              'The implementation follows the [documented ATT score](https://docs.doubleml.org/stable/guide/scores.html#binary-interactive-regression-model-irm). See [our method explanation](../../docs/causal-ml-method.md) and [the original observational report](../causal_ml/report.md).', '']
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--pilot', action='store_true');args=parser.parse_args()
    config=json.loads((ROOT/'configs/reliability.json').read_text())
    model_config=json.loads((ROOT/'configs/causal_ml.json').read_text())
    if args.pilot: config['replications']=2
    destination=ROOT/'reports'/('reliability_pilot' if args.pilot else 'reliability')
    destination.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    with threadpool_limits(limits=1):
        runs=simulate(config,model_config,destination)
        sensitivity=empirical(config,model_config) if not args.pilot else pd.DataFrame()
    summary=summarize(runs);summary.to_csv(destination/'simulation_summary.csv',index=False)
    if not args.pilot:
        sensitivity.to_csv(destination/'empirical_sensitivity.csv',index=False)
        plot(summary,destination)
        (destination/'report.md').write_text(report(summary,sensitivity,config))
    sources=json.loads((ROOT/'reports/causal_ml/manifest.json').read_text())
    files=['run_reliability.py','labor_causal_ml/simulation.py','labor_causal_ml/estimators.py','run_causal_ml.py','configs/reliability.json','configs/causal_ml.json']
    manifest={'config':config,'learner_config':model_config,'run_at_utc':datetime.now(timezone.utc).isoformat(),
              'seconds':time.perf_counter()-start,'sources':sources['sources'],'versions':sources['versions'],
              'code_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files}}
    (destination/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(summary.to_string(index=False),flush=True);print(f'Elapsed: {manifest["seconds"]:.1f}s',flush=True)


if __name__=='__main__':main()
