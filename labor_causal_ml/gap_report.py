"""Render aggregate results of the paired comparison of earnings-effect estimates."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd


LEARNERS = {'ridge_logit': 'Regularized regression', 'boosting': 'Boosted trees'}
CONTRASTS = {'CPS1-NSW': 'CPS − experiment', 'PSID1-NSW': 'PSID − experiment',
             'PSID1-CPS1': 'PSID − CPS'}


def money(x, signed=False):
    sign = '−' if x < 0 else '+' if signed and x > 0 else ''
    return f'{sign}${abs(x):,.0f}'


def gap_figure(rows, output):
    fig, ax = plt.subplots(figsize=(8, 4.5), layout='constrained')
    colors = ['#1b756e', '#763b67']
    y_positions, labels = [], []
    for i, (name, label) in enumerate(LEARNERS.items()):
        selected = rows[rows.learner == name].set_index('contrast')
        for j, (contrast, description) in enumerate(CONTRASTS.items()):
            row = selected.loc[contrast]
            y = 6 - 4*i - j
            ax.plot([row.simul_ci95_low, row.simul_ci95_high], [y, y], color=colors[i], lw=1.8)
            ax.scatter(row.estimate, y, s=40, color=colors[i], zorder=3,
                       label=label if j == 0 else None)
            y_positions.append(y)
            labels.append(description)
    ax.set_yticks(y_positions, labels)
    ax.axvline(0, color='#48484B', lw=1, ls='--')
    ax.set_xlabel('Difference in estimated 1978 earnings gains (1982 US dollars)')
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:,.0f}'))
    ax.set_title('Paired gaps with simultaneous 95% intervals', loc='left', fontweight='bold', pad=12)
    ax.spines[['left', 'top', 'right']].set_visible(False)
    ax.tick_params(axis='y', length=0, pad=8)
    ax.grid(axis='x', alpha=.15)
    ax.set_axisbelow(True)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.18), ncol=2, frameon=False)
    with plt.rc_context({'svg.fonttype': 'none', 'svg.hashsalt': 'labor-causal-ml-joint-gaps'}):
        fig.savefig(output, metadata={'Date': None, 'Title': 'Paired gaps with simultaneous 95% intervals'})
    plt.close(fig)


def write_report(out):
    out = Path(out)
    manifest = json.loads((out / 'manifest.json').read_text())
    all_splits = pd.read_csv(out / 'contrasts.csv')
    rows = all_splits[all_splits.split_seed == manifest['primary_seed']]
    if len(rows) != len(LEARNERS)*len(CONTRASTS):
        raise ValueError('The primary comparison requires all six gaps.')
    indexed = rows.set_index(['learner', 'contrast'])
    split_results = manifest['inference_by_split']
    global_p = split_results[str(manifest['primary_seed'])]['global_max_test_p_value']
    other_p = [result['global_max_test_p_value'] for split, result in split_results.items()
               if int(split) != manifest['primary_seed']]
    split_text = ', '.join(f'{p:.3f}' for p in other_p)
    count = int((rows.p_value_fwer < .05).sum())
    table = []
    for name, label in LEARNERS.items():
        for key, desc in CONTRASTS.items():
            r = indexed.loc[(name, key)]
            table.append(f'| {label} | {desc} | {money(r.estimate, True)} | {money(r.simul_ci95_low)} to {money(r.simul_ci95_high)} | {r.p_value_fwer:.3f} |')

    tree = indexed.loc[('boosting', 'CPS1-NSW')]
    psid = indexed.loc[('ridge_logit', 'PSID1-CPS1')]
    components = pd.read_csv(out / 'variance_components.csv')
    between_surveys = components[components.is_primary & (components.contrast == 'PSID1-CPS1')]
    survey_variance = between_surveys.pivot(index='learner', columns='source', values='variance')
    psid_share = survey_variance['PSID1'] / survey_variance.sum(axis=1)
    lines = ['# How different are the CPS, PSID and experimental earnings estimates?', '',
             f'The overall test gave **p = {global_p:.3f}**. If the underlying earnings estimates agreed across all three sources and both models, sampling variation alone would produce a largest standardized gap at least this big about {100*global_p:.0f}% of the time under our assumptions. At the 5% threshold, {count} of the six comparisons show a detectable difference.', '',
             f'The boosted-tree CPS estimate comes within {money(abs(tree.estimate))} of the experiment. Its simultaneous 95% interval allows a gap from {money(tree.simul_ci95_low)} to {money(tree.simul_ci95_high)}. The regularized model estimates that switching from CPS to PSID raises the estimated gain by {money(psid.estimate)}. That gap could plausibly range from {money(psid.simul_ci95_low)} to {money(psid.simul_ci95_high)}. Even the direction is uncertain.', '',
             '## Six paired comparisons', '',
             'All figures are differences between estimated average gains in annual 1978 earnings, in 1982 US dollars. A positive gap means the first comparison group gives a larger estimate. Intervals and p-values below account for examining all six comparisons together.', '',
             '| Model | Difference | Estimated gap | Simultaneous 95% interval | Adjusted p |',
             '|---|---|---:|---:|---:|', *table, '',
             '![Point estimates and simultaneous 95% intervals for the six paired gaps](gaps.svg)', '',
             '## Why the comparisons are paired', '',
             'All five estimates use the same 185 trainees. Their observed average earnings enter each estimate and cancel in a difference. The trainees’ baseline characteristics still influence our predictions of their earnings without training. We align their contributions across estimates and use the same source-specific variation wherever a group is reused. The experimental controls (260), CPS controls (15,992) and PSID controls (2,490) form three distinct comparison samples. [Original point estimates](../psid/comparison.csv)', '',
             f'The PSID controls account for {psid_share["boosting"]:.0%} of the estimated sampling variance of the PSID–CPS gap for boosted trees and {psid_share["ridge_logit"]:.0%} for regularized regression. The earlier analysis found that ten PSID controls carried about two-thirds of the boosted model’s control weight. This helps explain why the large CPS sample still leaves a wide interval for the difference. [Variance by source](variance_components.csv) · [PSID weight diagnostics](../psid/report.md)', '',
             '## Test and uncertainty', '',
             'The primary analysis uses the published five-fold split and model settings. We compute each estimate’s first-order contribution per person and center it within its source. We sum the four source covariance matrices conditional on their sample sizes. For each gap, its variance includes the covariance of the two estimates. Marginal standard errors can therefore differ slightly from the earlier pooled-sample estimates. [Source contributions](variance_components.csv)', '',
             'For the global test, the null says all six population gaps are zero. Under this null we simulate the largest absolute standardized gap using their joint Gaussian distribution and its estimated covariance. The global p-value measures how often sampling variation in this approximation yields a maximum at least as large as the observed maximum. The same distribution supplies a simultaneous critical value and an adjusted p-value for each gap. See the [run manifest](manifest.json), [individual and simultaneous results](contrasts.csv), and [multiplier-inference reference](https://doi.org/10.1214/13-AOS1161).', '',
             f'We specified this test after seeing the point estimates and influence checks. Applying it to the two other published fold splits gave overall p-values of {split_text}. [All splits](contrasts.csv)', '',
             '## Scope of the conclusion', '',
             'Inference assumes independent people within and across the distinct source groups, apart from the shared trainees and deliberate reuse of a group across models. We lack survey design and clustering variables for a design-based variance estimate. The approximation also relies on adequate overlap and sufficiently accurate prediction of untreated earnings and sample membership. The earlier reliability study found sensitivity to a few controls and poor interval coverage in some simulation designs. [Reliability study](../reliability/report.md)', '',
             'A high p-value leaves equality and a range of economically relevant differences consistent with these data. Establishing agreement to a particular dollar tolerance would require a stated equivalence margin and sufficiently narrow intervals. Causal interpretation also requires credible identification for the observational comparisons.', '',
             'The primary intervals use an approximation based on the fitted models. We also redrew people and trained the models again, allowing influential survey controls to appear several times in one sample and disappear from another. [Results of resampling and retraining](refits/report.md)', '',
             '## Reproduce', '',
             'With the repository environment active, run `python run_gap_inference.py`. The command reconstructs predictions from checksum-verified sources, checks the estimates against the published tables, and generates the results and figure. Run `python run_gap_refits.py` to reproduce the resampling check.', '']
    gap_figure(rows, out / 'gaps.svg')
    (out / 'report.md').write_text('\n'.join(lines))
