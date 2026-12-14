"""Render the pre-training earnings placebo from the aggregate analysis tables."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import pandas as pd


MODELS = {'none': 'Randomized difference in means',
          'ridge_logit': 'Regularized regression', 'boosting': 'Boosted trees'}
GROUPS = {'NSW': 'Experiment', 'CPS1': 'CPS', 'PSID1': 'PSID'}
ORDER = [('NSW', 'none'), ('CPS1', 'ridge_logit'), ('CPS1', 'boosting'),
         ('PSID1', 'ridge_logit'), ('PSID1', 'boosting')]


def dollars(value):
    sign = '−' if value < 0 else ''
    return f'{sign}${abs(value):,.0f}'


def interval(row):
    return f'{dollars(row.ci95_low)} to {dollars(row.ci95_high)}'


def draw_intervals(results, destination):
    fig, ax = plt.subplots(figsize=(8, 3.5), layout='constrained')
    labels = []
    for i, (source, learner) in enumerate(ORDER):
        row = results.loc[(source, learner)]
        y = len(ORDER) - i
        color = {'NSW': '#3b4651', 'CPS1': '#16746e', 'PSID1': '#8d456a'}[source]
        ax.hlines(y, row.ci95_low, row.ci95_high, color=color, linewidth=2)
        ax.scatter(row.estimate, y, color=color, zorder=3)
        label = 'Experiment' if source == 'NSW' else f'{GROUPS[source]} · {MODELS[learner]}'
        labels.append(label)
    ax.set_yticks(range(len(labels), 0, -1), labels)
    ax.set_ylim(.55, len(labels) + .55)
    ax.axvline(0, color='#494d52', linestyle='--', linewidth=1)
    ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    ax.set_axisbelow(True)
    ax.grid(axis='x', alpha=.16)
    ax.tick_params(axis='y', length=0)
    ax.spines[['left', 'top', 'right']].set_visible(False)
    ax.set_title('Earnings gaps before job training', loc='left', fontweight='bold', pad=12)
    ax.set_xlabel('Trainees minus comparison group (1982 US dollars)\nPoints show estimates. Lines show individual 95% intervals.')
    with plt.rc_context({'svg.fonttype': 'none', 'svg.hashsalt': 'nsw-pre-training-placebo'}):
        fig.savefig(destination, metadata={'Date': None, 'Title': 'Pre-training earnings gaps'})
    plt.close(fig)


def write_report(directory):
    directory = Path(directory)
    estimates = pd.read_csv(directory / 'estimates.csv')
    gaps = pd.read_csv(directory / 'contrasts.csv')
    raw = pd.read_csv(directory / 'raw_means.csv').set_index('sample')
    primary = estimates[estimates.is_primary].set_index(['specification', 'sample', 'learner'])
    stable = primary.loc['stable_indicators']
    wider = primary.loc['all_demographics']
    experiment = stable.loc[('NSW', 'none')]
    cps, psid = (stable.loc[(key, 'boosting')] for key in ('CPS1', 'PSID1'))
    cps_sensitivity, psid_sensitivity = (wider.loc[(key, 'boosting')] for key in ('CPS1', 'PSID1'))
    table = []
    for key in ORDER:
        model = MODELS[key[1]]
        first, second = stable.loc[key], wider.loc[key]
        other = 'Same experimental comparison' if key[0] == 'NSW' else f'{dollars(second.estimate)} ({interval(second)})'
        table.append(f'| {GROUPS[key[0]]} | {model} | {dollars(first.estimate)} ({interval(first)}) | {other} |')

    vs_experiment = gaps[gaps.is_primary & (gaps.specification == 'stable_indicators') & (gaps.right == 'NSW')]
    below_zero = int((vs_experiment.simul_ci95_high < 0).sum())
    gap_count = 'all four' if below_zero == 4 else f'{below_zero} of four'
    split_table = estimates[(estimates.specification == 'stable_indicators') & (estimates['sample'] != 'NSW')]
    split_counts = int(split_table.split_seed.nunique())
    lines = [
        '# Did the groups already differ before job training?', '',
        f'The future trainees and randomized controls had nearly identical average pre-training earnings. Their difference was **{dollars(experiment.estimate)}** (95% interval {interval(experiment)}). The same trainees had much lower earnings than the survey controls. After adjusting for the two historical race and ethnicity indicators, boosted trees estimated gaps of **{dollars(cps.estimate)} with CPS** and **{dollars(psid.estimate)} with PSID**.', '',
        'Training occurred later, so its causal effect on these earnings is zero. A negative gap means the future trainees were already earning less than the people used to represent them. The estimates are in 1982 US dollars. [Original study and sample construction](https://users.nber.org/~rdehejia/papers/dehejia_wahba_jasa.pdf) · [Data units](https://vincentarelbundock.github.io/Rdatasets/doc/camerondata/nswproject.html)', '',
        '## Estimates on the primary split', '',
        '| Comparison | Model | Two indicators, gap (95% interval) | Six demographics, gap (95% interval) |',
        '|---|---|---:|---:|', *table, '',
        '![Pre-training earnings gaps with individual 95% intervals](placebo.svg)', '',
        f'Before adjustment, the trainees averaged {dollars(raw.loc["NSW", "treated_mean"])}. The randomized controls averaged {dollars(raw.loc["NSW", "control_mean"])}, CPS controls {dollars(raw.loc["CPS1", "control_mean"])}, and PSID controls {dollars(raw.loc["PSID1", "control_mean"])}. The same 185 trainees appear in every comparison. [Sample means and counts](raw_means.csv)', '',
        '## What we allowed the models to see', '',
        'The primary specification uses the historical Black and Hispanic indicators as proxies for characteristics that predate training. For each survey we fit the same five-fold doubly robust estimators as in the 1978 analysis. We use 1974 earnings only as the outcome. We exclude every earnings variable from the predictors, including 1975 and 1978 earnings. The randomized comparison is the unadjusted difference in means.', '',
        f'As a sensitivity check, we add age, education, marital status, and high-school completion status as recorded in the source files. Their timing relative to the placebo earnings period is uncertain. With these six demographics, the boosted-tree gaps shrink to {dollars(cps_sensitivity.estimate)} with CPS and {dollars(psid_sensitivity.estimate)} with PSID. The future trainees still earned substantially less in both comparisons.', '',
        '## How much of the difference could be chance?', '',
        f'The intervals in the table apply to each earnings gap individually. We also paired the estimates on the shared trainees and calculated simultaneous 95% intervals across six comparisons between groups. In the two-indicator analysis, {gap_count} survey-versus-experiment intervals fall entirely below zero. We ran the analysis on {split_counts} fold splits to check sensitivity to how the data were divided. [Paired comparisons and adjusted p-values](contrasts.csv) · [Estimates for every split](estimates.csv)', '',
        'Intervals use an independent-person sampling approximation within each source. The released files lack the information needed to account for the original survey designs. The exercise was exploratory and followed our earlier analyses of these samples.', '',
        '## What this tells us about the 1978 result', '',
        'Demographic adjustment alone leaves a substantial pre-training earnings gap. One reason is how the groups were selected. The experimental subset includes later entrants with a history of unemployment. There is also a measurement difference. The NSW field labeled 1974 earnings covers months 13–24 before each person’s assignment, while survey earnings refer to the calendar year. Both comparisons look backward, but their dates do not align for everyone. [Smith and Todd, study of the original records](https://doi.org/10.1016/j.jeconom.2004.04.011)', '',
        'The 1978 models also used two years of prior earnings. How much bias remains after that extra adjustment is still open. Subtracting these placebo gaps from the estimated 1978 gain would assume the same bias across different outcomes and different models. [1978 earnings estimates](../psid/report.md) · [Paired tests for the 1978 estimates](../gaps/report.md)', '',
        '## Reproduce', '',
        'From the repository root, activate the project environment and run `python run_placebo.py` to recreate the tables, figure, and report. [Sources, settings, and checksums](manifest.json)', '',
    ]
    draw_intervals(stable, directory / 'placebo.svg')
    (directory / 'report.md').write_text('\n'.join(lines))
