"""Render the side-by-side comparison from the saved aggregate tables."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd

LABELS = {'ridge_logit': 'Regularized regression', 'boosting': 'Boosted trees'}
COLORS = {'NSW': '#344353', 'CPS1': '#207977', 'PSID1': '#81304d'}


def dollars(value, *, sign=False):
    prefix = '−' if value < 0 else '+' if sign else ''
    return f'{prefix}${abs(value):,.0f}'


def effect_figure(comparison, out):
    rows = comparison[comparison.method != 'Raw observational difference']
    fig, ax = plt.subplots(figsize=(8, 3.65), layout='constrained')
    positions = [4.5, 3, 2, .5, -.5]
    for pos, r in zip(positions, rows.itertuples()):
        ax.plot([r.ci95_low, r.ci95_high], [pos, pos], lw=2, color=COLORS[r.sample], solid_capstyle='round')
        ax.scatter(r.estimate, pos, s=48, facecolor=COLORS[r.sample], zorder=3)
    labels = ['Experimental benchmark' if r.sample == 'NSW' else f'{r.sample[:-1]}  ·  {LABELS[r.learner]}' for r in rows.itertuples()]
    ax.set_yticks(positions, labels)
    ax.set_ylim(-1.1, 5.2)
    ax.axvline(0, color='#8a9197', lw=1, ls='--')
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:,.0f}'))
    ax.grid(axis='x', alpha=.15); ax.set_axisbelow(True)
    ax.spines[['left', 'top', 'right']].set_visible(False)
    ax.tick_params(axis='y', length=0, pad=9)
    ax.set_xlabel('Difference in annual 1978 earnings (1982 US dollars)')
    ax.set_title('Earnings gains by comparison group', loc='left', fontweight='bold', pad=12)
    with plt.rc_context({'svg.fonttype': 'none', 'svg.hashsalt': 'labor-causal-ml-psid'}):
        fig.savefig(out / 'effects.svg', metadata={'Date': None, 'Title': 'Earnings effects and approximate 95% intervals'})
    plt.close(fig)


def write_report(out):
    out = Path(out)
    manifest = json.loads((out / 'manifest.json').read_text())
    seed = manifest['config']['primary_seed']
    comparison = pd.read_csv(out / 'comparison.csv')
    sample = pd.read_csv(out / 'sample.csv').set_index('group')
    estimates = pd.read_csv(out / 'estimates.csv').query("method == 'DR ATT'")
    checks = pd.read_csv(out / 'sensitivity.csv')
    diagnostics = pd.read_csv(out / 'diagnostics.csv').query('seed == @seed').set_index('learner')
    balance = pd.read_csv(out / 'balance.csv')
    cps_dir = out.parent / 'causal_ml'
    cps_diagnostics = pd.read_csv(cps_dir / 'diagnostics.csv').query('seed == @seed').set_index('learner')
    dr = comparison[comparison.method == 'DR ATT'].set_index(['sample', 'learner'])
    experiment = comparison[comparison['sample'] == 'NSW'].iloc[0]
    raw = comparison[(comparison['sample'] == 'PSID1') & (comparison.method == 'Raw observational difference')].iloc[0]
    treated, controls = sample.loc['NSW trainees'], sample.loc['PSID1 controls']
    rows = ['# Does the job-training earnings gain hold with PSID controls?', '',
            f"With the full Panel Study of Income Dynamics (PSID1) comparison group, the estimated average 1978 earnings gain for the same {int(treated['count'])} NSW trainees is {dollars(dr.loc[('PSID1','ridge_logit'), 'estimate'])} using regularized regression and {dollars(dr.loc[('PSID1','boosting'), 'estimate'])} using boosted trees. Both primary estimates are positive and larger than their CPS counterparts. The PSID controls provide fewer close comparisons, which makes the precise gains uncertain.", '',
            '| Comparison | Model | Estimated gain | Approximate 95% interval |', '|---|---|---:|---:|']
    for r in comparison[comparison.method != 'Raw observational difference'].itertuples():
        rows.append(f"| {r.sample} | {LABELS.get(r.learner, 'Randomized difference in means')} | {dollars(r.estimate, sign=True)} | {dollars(r.ci95_low)} to {dollars(r.ci95_high)} |")
    rows.extend(['', '![Estimates and approximate 95% intervals by group](effects.svg)', '',
                 f"Trainees averaged {dollars(treated.mean_re75)} in 1975, before training, while the {int(controls['count']):,} PSID controls averaged {dollars(controls.mean_re75)}. By 1978, average earnings were {dollars(treated.mean_re78)} and {dollars(controls.mean_re78)}, giving a raw difference of {dollars(raw.estimate)}. Historical earnings are expressed in 1982 US dollars. [Source documentation](https://vincentarelbundock.github.io/Rdatasets/doc/camerondata/nswproject.html)", '',
                 '## How much evidence comes from comparable controls?', '',
                 'These diagnostics use the primary split. Effective sample size describes how concentrated the control weights are. It equals the actual control count when everyone receives equal weight.', '',
                 '| Model | Effective controls, CPS | Effective controls, PSID | PSID weight on top 10 controls | PSID estimate after removing those 10 and refitting |', '|---|---:|---:|---:|---:|'])
    for name, label in LABELS.items():
        row = diagnostics.loc[name]
        refit = checks[(checks.learner == name) & (checks.check == 'remove_top_controls_and_refit') & (checks.setting == 10)].iloc[0]
        rows.append(f'| {label} | {cps_diagnostics.loc[name].control_effective_sample_size:.1f} | {row.control_effective_sample_size:.1f} | {row.top_10_control_weight_share:.0%} | {dollars(refit.estimate, sign=True)} |')
    rows.extend(['', 'Removing controls also changes the training folds. These refits show sensitivity to the available comparison group. Their spread measures a different source of variation from the sampling intervals above.', '',
                 '| Model | PSID estimate across three splits | Largest absolute standardized difference after weighting |', '|---|---:|---:|'])
    for name, label in LABELS.items():
        subset = estimates[estimates.learner == name].estimate
        b = balance[balance.learner == name]; most = b.loc[b.weighted_smd.abs().idxmax()]
        rows.append(f'| {label} | {dollars(subset.min(), sign=True)} to {dollars(subset.max(), sign=True)} | {abs(most.weighted_smd):.2f} ({most.covariate}) |')
    rows.extend(['', '## Design and interpretation', '',
                 f"The only intended design change from the CPS study was the source of the untreated comparison group. We retained the same NSW trainees, eight baseline covariates, cross-fitted doubly robust ATT score, two model pairs, five folds, three seeds, and published hyperparameters. The 260 randomized controls enter only the experimental benchmark of {dollars(experiment.estimate, sign=True)}. [Method](../../docs/causal-ml-method.md) · [Settings](../../configs/causal_ml.json)", '',
                 'Each model estimates what trainees would have earned without training. That requires adequate controls for the trainees and comparability of untreated outcomes given the recorded characteristics. Differences in earnings measurement, local labor markets, or unobserved selection could affect the comparison. [Smith and Todd (2005)](https://doi.org/10.1016/j.jeconom.2004.04.011)', '',
                 'The intervals use the existing independent-observation approximation and omit PSID survey-design adjustments. The boosted-tree PSID interval includes zero. Since all three comparisons share trainees and the experimental benchmark has sampling uncertainty, the differences between point estimates are descriptive. A formal test of equivalence would require an explicit equivalence margin and joint uncertainty for the differences.', '',
                 '## Reproduce the comparison', '',
                 'From the repository root, activate the Python environment described in the README and run `python run_psid.py`. The command uses the published CPS results and the full 2,490-person PSID1 group. It verifies the source bytes, then regenerates the PSID tables, this report and the figure. The run manifest records file hashes, data sources and software versions. [Manifest](manifest.json) · [Full PSID sample documentation](https://vincentarelbundock.github.io/Rdatasets/doc/DAAG/psid1.html)', '',
                 'The [estimate table](estimates.csv) also contains the unadjusted, outcome-regression-only and normalized weighting estimates. The [weight diagnostics](diagnostics.csv), [covariate balance](balance.csv), [sensitivity results](sensitivity.csv), and [fold counts](fold_audit.csv) provide the detailed checks.', ''])
    effect_figure(comparison, out)
    (out / 'report.md').write_text('\n'.join(rows))
