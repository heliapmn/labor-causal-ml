"""Render the 1978 untreated-comparison report from aggregate results."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import pandas as pd


SURVEYS = {'CPS1': 'CPS', 'PSID1': 'PSID'}
MODELS = {'ridge_logit': 'Regularized regression', 'boosting': 'Boosted trees'}


def dollars(value):
    sign = '−' if value < 0 else ''
    return f'{sign}${abs(value):,.0f}'


def dollar_range(low, high):
    return f'{dollars(low)} to {dollars(high)}'


def draw_influence(estimates, deletions, seeds, path):
    """Track the refitted gap from the full sample to three nested deletions."""
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(9, 6),
                             layout='constrained')
    styles = [('#174c59', 'o', '-'), ('#9b486c', 's', '--'), ('#a66b12', '^', ':')]
    for r, (learner, model_name) in enumerate(MODELS.items()):
        for c, (sample, survey_name) in enumerate(SURVEYS.items()):
            ax = axes[r, c]
            for i, seed in enumerate(seeds):
                key = (sample, learner, seed)
                base = estimates.loc[key, 'estimate']
                after = deletions.loc[key].sort_index()
                color, marker, linestyle = styles[i]
                ax.plot([0, *after.index], [base, *after.refit_estimate], color=color,
                        marker=marker, linestyle=linestyle, lw=2, ms=5,
                        label='Primary split' if i == 0 else f'Split {i + 1}')
            ax.set_title(f'{survey_name} · {model_name}', loc='left', fontsize=11, weight='bold')
            ax.axhline(0, color='#62666a', linewidth=.9, zorder=0)
            ax.set_axisbelow(True)
            ax.grid(axis='y', alpha=.18)
            ax.set_xticks([0, 1, 5, 10])
            ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
            ax.spines[['top', 'right']].set_visible(False)
    fig.supylabel('Adjusted 1978 earnings gap (1982 US dollars)', fontsize=11)
    fig.supxlabel('Number of highest-weight survey controls removed', fontsize=11)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside upper center',
               ncols=3, frameon=False)
    with plt.rc_context({'svg.fonttype': 'none', 'svg.hashsalt': 'nsw-untreated-influence'}):
        fig.savefig(path, metadata={'Date': None, 'Title': 'Untreated earnings gaps after deleting high-weight controls'})
    plt.close(fig)


def write_report(directory):
    directory = Path(directory)
    base = pd.read_csv(directory / 'estimates.csv')
    trimmed = pd.read_csv(directory / 'deletions.csv')
    raw = pd.read_csv(directory / 'raw_means.csv').set_index('sample')
    recurrence = pd.read_csv(directory / 'top_ten_recurrence.csv').set_index(['sample', 'learner'])
    ties = pd.read_csv(directory / 'cutoff_ties.csv')
    primary = int(base.loc[base.is_primary, 'split_seed'].unique().item())
    seeds = [primary, *sorted(set(base.split_seed) - {primary})]
    estimates = base.set_index(['sample', 'learner', 'split_seed']).sort_index()
    deletions = trimmed.set_index(['sample', 'learner', 'split_seed', 'removed']).sort_index()
    interval_count = int(((base.ci95_low <= 0) & (base.ci95_high >= 0)).sum())

    baseline_rows, influence_rows, findings = [], [], []
    for sample, survey in SURVEYS.items():
        for learner, model in MODELS.items():
            subset = estimates.loc[(sample, learner)]
            first = subset.loc[primary]
            values = ' | '.join(dollars(subset.loc[seed, 'estimate']) for seed in seeds)
            baseline_rows.append(f'| {survey} | {model} | {values} | {dollar_range(first.ci95_low, first.ci95_high)} |')
            removals = deletions.loc[(sample, learner, primary)]
            changes = ' | '.join(dollars(removals.loc[k, 'change_from_original']) for k in (1, 5, 10))
            influence_rows.append(f'| {survey} | {model} | {first.control_effective_sample_size:.1f} | '
                                  f'{first.top_10_control_weight_share:.1%} | {changes} |')
            if learner == 'boosting':
                ten = deletions.loc[(sample, learner)].xs(10, level='removed')
                span = dollar_range(ten.change_from_original.min(), ten.change_from_original.max())
                findings.append(f'With **{survey}**, the primary boosted-tree estimate moved from '
                                f'{dollars(first.estimate)} to {dollars(ten.loc[primary, "refit_estimate"])}. '
                                f'Across the three splits, removing ten controls changed it by {span}.')

    cps, psid = (estimates.loc[(s, 'boosting', primary)] for s in SURVEYS)
    repeat_cps, repeat_psid = (recurrence.loc[(s, 'boosting')] for s in SURVEYS)
    psid_ten = deletions.loc[('PSID1', 'boosting', primary, 10)]
    cps_ties = ties.loc[ties.is_primary & (ties['sample'] == 'CPS1') & (ties.learner == 'boosting') & (ties.removed == 10)]
    tie_note = 'The published rankings break equal odds by original survey row order.'
    if len(cps_ties) > 1:
        tie_range = dollar_range(cps_ties.refit_estimate.min(), cps_ties.refit_estimate.max())
        tie_note += (f' Two CPS controls tied for tenth place in the primary boosted-tree fit. Choosing either gives refitted '
                     f'gaps ranging from {tie_range}. This choice affects the size of the CPS shift. [Refits for all cutoff ties](cutoff_ties.csv)')
    count_text = 'All 12' if interval_count == 12 else f'{interval_count} of the 12'
    top_ten = trimmed.loc[trimmed.removed == 10]
    reversals = (top_ten.original_estimate * top_ten.refit_estimate < 0).groupby(top_ten['sample']).sum()
    lines = [
        '# How well do CPS and PSID reproduce untreated earnings?', '',
        f'Dropping the ten highest-weight survey controls reversed the sign of the earnings gap in '
        f'**{reversals["PSID1"]} of 6 PSID fits** and **{reversals["CPS1"]} of 6 CPS fits**. '
        f'With everyone included, the primary boosted-tree gap was {dollars(cps.estimate)} with CPS and {dollars(psid.estimate)} with PSID. '
        f'{count_text} individual 95% intervals across models, surveys and splits include zero. '
        'The primary intervals allow discrepancies exceeding $1,000.', '',
        'We compare the same 260 NSW controls with untreated CPS and PSID survey groups. None of the 185 NSW trainees enter this analysis. '
        'A positive gap means the NSW controls earned more in 1978 than the survey-based estimate for people with their characteristics. '
        'The dollar units are 1982 US dollars. [Original 1978 results for trainees](../psid/report.md) · '
        '[Smith and Todd on comparisons among untreated groups](https://doi.org/10.1016/j.jeconom.2004.04.011)', '',
        '## How much does the split matter?', '',
        '| Survey | Model | Primary split | Split 2 | Split 3 | Primary 95% interval |',
        '|---|---|---:|---:|---:|---:|', *baseline_rows, '',
        f'The unadjusted average was {dollars(raw.loc["CPS1", "nsw_mean"])} for the NSW controls, '
        f'{dollars(raw.loc["CPS1", "survey_mean"])} for the {int(raw.loc["CPS1", "n_survey"]):,} CPS controls and '
        f'{dollars(raw.loc["PSID1", "survey_mean"])} for the {int(raw.loc["PSID1", "n_survey"]):,} PSID controls. '
        'Each split reassigns the same people to five training and prediction folds. These are three views of the same observations. '
        '[Raw averages](raw_means.csv) · [Estimates and intervals for every split](estimates.csv)', '',
        '## Do a few survey controls drive the estimates?', '',
        findings[0], '', findings[1], '',
        '![Adjusted earnings gaps as high-weight survey controls are removed, for each survey, model, and split](influence.svg)', '',
        'The table shows weight concentration on the primary split and the **change from the full-sample estimate** '
        'after each removal. A positive change moves the estimated gap upward.', '',
        '| Survey | Model | Effective control count | Weight on top 10 | Remove 1 | Remove 5 | Remove 10 |',
        '|---|---|---:|---:|---:|---:|---:|', *influence_rows, '',
        'The model gives a survey control more weight when their recorded characteristics resemble those of the NSW controls. '
        'These weights come from predicted odds of belonging to the NSW group. Survey sampling weights serve a different purpose. '
        'The effective control count equals the actual survey count when weights are equal and falls as weight concentrates. '
        'The contribution of a high-weight person also depends on how far their earnings fell from the model prediction.', '',
        'For each model, survey and split, we rank controls once by their original held-out odds, then remove the top 1, 5 or 10. '
        'Each time we keep all 260 NSW controls and refit both the earnings model and the group-membership model. '
        'Every remaining person stays in their original fold. Each point in the chart is a separate fit. '
        f'For boosted trees with PSID on the primary split, holding the original predictions fixed while deleting ten records changes the gap by '
        f'{dollars(psid_ten.fixed_prediction_change)}. Refitting on the remaining people gives a total change of '
        f'{dollars(psid_ten.change_from_original)}. The deleted records themselves account for much of the movement. '
        '[All deletion results](deletions.csv)', '',
        tie_note, '',
        f'For boosted trees, {int(repeat_cps.common_to_all_splits)} CPS controls and {int(repeat_psid.common_to_all_splits)} PSID controls appeared '
        f'in their survey’s top ten on all three splits. The three top-ten lists contained {int(repeat_cps.unique_controls)} distinct CPS controls '
        f'and {int(repeat_psid.unique_controls)} distinct PSID controls in total. '
        '[Top-ten recurrence by survey and model](top_ten_recurrence.csv)', '',
        'We also compared each primary-split top-ten deletion with refits that drop ten randomly chosen survey controls. '
        'This shows how unusual the change is relative to removing the same number of ordinary survey records. '
        '[Random deletion comparison](random/report.md)', '',
        '## What this tells us about the training estimate', '',
        'Both groups went without NSW training. A remaining earnings gap can therefore reflect differences in who was sampled, '
        'how earnings were measured, or how the model adjusted for observed characteristics. Even a small gap can come with substantial uncertainty. '
        'These 260 controls and the 185 trainees are different realized samples. This exercise cannot give the exact bias in the original $1,797 estimate.', '',
        'We used the original eight predictors, including both years of prior earnings, the published learner settings and the same three seeds. '
        'Full-sample intervals use influence contributions centered separately within NSW and within each survey, with their sample sizes held fixed. '
        'They are approximate individual intervals and assume independent observations within each source. Shared NSW controls and reused survey records correlate the estimates. '
        'Weak overlap and unavailable survey-design information limit precision. The deletion paths measure sensitivity to the chosen records. '
        '[Estimation method](../../docs/causal-ml-method.md) · [1974 placebo](../placebo/report.md)', '',
        '## Reproduce', '',
        f'Run `python run_untreated.py` from the repository root with the project environment active. '
        f'The split seeds in table order are {", ".join(map(str, seeds))}. [Settings, data sources and software versions](manifest.json)', '',
    ]
    draw_influence(estimates, deletions, seeds, directory / 'influence.svg')
    (directory / 'report.md').write_text('\n'.join(lines))
