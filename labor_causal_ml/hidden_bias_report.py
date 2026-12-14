"""Render the CPS hidden-confounding analysis from the published aggregate tables."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


YEARS = {'re74': '1974, with 1975 retained', 're75': '1975, with 1974 retained',
         're74_re75': '1974 and 1975 together'}


def money(x):
    return f'{"−" if x < 0 else "+" if x > 0 else ""}${abs(x):,.0f}'


def pct(x):
    if not np.isfinite(x):
        return 'unavailable'
    if x == 0:
        return '0%'
    return f'{100*x:.2f}%' if abs(x) < .01 else f'{100*x:.1f}%'


def threshold_plot(joint, output):
    rows = [('Most adverse alignment', 'ci_multiple', 'point_multiple'),
            ('Past-earnings alignment strength,\nadverse direction',
             'observed_alignment_ci_multiple', 'observed_alignment_point_multiple')]
    fig, ax = plt.subplots(figsize=(8, 3.2), layout='constrained')
    for y, (_, ci, point) in enumerate(rows):
        left, right = joint[ci], joint[point]
        ax.hlines(y, left, right, color='#b6bfc3', lw=2)
        ax.scatter(left, y, color='#126b64', marker='s', s=55, zorder=3,
                   label='95% interval reaches zero' if y == 0 else None)
        ax.scatter(right, y, color='#793c61', s=65, zorder=3,
                   label='Point bound reaches zero' if y == 0 else None)
        for value, dy in [(left, -16), (right, 8)]:
            ax.annotate(pct(value), xy=(value, y), xytext=(0, dy), textcoords='offset points',
                        ha='center', color='#272e31', fontsize=9)
    ax.set_yticks([0, 1], [item[0] for item in rows])
    ax.set_ylim(1.55, -.60)
    ax.set_xlim(left=0, right=max(joint[spec[2]] for spec in rows)*1.12)
    ax.set_axisbelow(True)
    ax.grid(axis='x', alpha=.18)
    ax.spines[['left', 'top', 'right']].set_visible(False)
    ax.tick_params(axis='y', length=0, pad=8)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel('Fraction of both past-earnings benchmark strengths')
    ax.set_title('How much hidden confounding would allow a zero gain?', loc='left', fontweight='bold', pad=12)
    ax.legend(loc='upper center', bbox_to_anchor=(.50, -.33), ncol=2, frameon=False, fontsize=9)
    with plt.rc_context({'svg.fonttype': 'none', 'svg.hashsalt': 'cps-hidden-confounding'}):
        fig.savefig(output, metadata={'Date': None, 'Title': 'Past-earnings benchmarks for a zero training gain'})
    plt.close(fig)


def write_report(directory):
    directory = Path(directory)
    full = pd.read_csv(directory / 'full.csv')
    benchmarks = pd.read_csv(directory / 'benchmarks.csv')
    main = full.loc[full.is_primary & (full.learner == 'boosting')].iloc[0]
    primary = benchmarks.loc[benchmarks.is_primary & (benchmarks.learner == 'boosting')].set_index('omitted')
    joint = primary.loc['re74_re75']
    all_joint = benchmarks.loc[(benchmarks.learner == 'boosting') & (benchmarks.omitted == 're74_re75')]
    k = joint.point_multiple
    table, alignment_table = [], []
    for key, name in YEARS.items():
        r = primary.loc[key]
        table.append(f'| {name} | {money(r.short_estimate)} | {pct(r.cf_y)} | {pct(r.cf_d)} |')
        alignment_table.append(f'| {name} | {pct(r.ci_multiple)} | {pct(r.point_multiple)} | '
                               f'{pct(r.observed_alignment_ci_multiple)} | {pct(r.observed_alignment_point_multiple)} |')
    lines = [
        '# Could hidden differences explain the CPS earnings estimate?', '',
        f'The boosted-tree CPS estimate is **{money(main.estimate)}** in annual 1978 earnings, with a conventional 95% interval from {money(main.ci95_low)} to {money(main.ci95_high)}. We asked what it would take for unmeasured differences between the 185 trainees and 15,992 CPS controls to explain this gain. All dollar figures are in 1982 US dollars. [Original estimates](../psid/comparison.csv)', '',
        f'**At the most adverse alignment**, a hidden factor with **{pct(k)} of each of the two strengths measured for past earnings together** would allow the point estimate to reach zero. At **{pct(joint.ci_multiple)}** of each strength, the 95% sensitivity interval already reaches zero. The first threshold concerns the size of the gain. The second also accounts for sampling uncertainty.', '',
        f'**Using the alignment strength observed for past earnings**, a factor acting in the opposite direction would need **{pct(joint.observed_alignment_point_multiple)}** of each benchmark strength to allow a zero point estimate, or **{pct(joint.observed_alignment_ci_multiple)}** to bring zero into the interval. The data reveal how past earnings behaved. The direction and alignment of a genuinely hidden factor remain assumptions.', '',
        '![Thresholds for the point estimate and confidence interval under two alignment assumptions](thresholds.svg)', '',
        '## What counts as a strong hidden factor?', '',
        'Imagine an unrecorded difference in local job opportunities. It could exaggerate the training gain if it helped predict what people would earn without training **and** was more prevalent among trainees than among otherwise comparable CPS controls. We measure the first strength as a share of unexplained earnings variation in CPS. We measure the second through the weights needed to make CPS controls resemble trainees. A stronger sorting factor can change those weights more.', '',
        'To put those strengths on a familiar scale, we withheld each year of past earnings and then both years together. Each reduced model used the same people and training folds as the full model. The two percentages measure the extra information recovered when the omitted earnings are added back.', '',
        '| Earnings omitted | Estimated gain with those earnings omitted | Share of residual earnings variation explained | Share of full squared-weight moment gained |',
        '|---|---:|---:|---:|', *table, '',
        f'For both years together, the two benchmark strengths are {pct(joint.cf_y)} and {pct(joint.cf_d)}. Taking {pct(k)} of each means a hidden factor would need to explain about **{pct(k*joint.cf_y)} of remaining CPS earnings variation** and account for **{pct(k*joint.cf_d)} on the weighting scale**, if the two changes line up in the most damaging way. These are fractions of variation, measured on two different scales.', '',
        f'With both earnings years withheld, the estimate moved from {money(main.estimate)} to {money(joint.short_estimate)}. That change points downward. A hidden difference that explains away the published positive estimate would instead have to be biasing it upward.', '',
        '## How much does alignment matter?', '',
        'Alignment describes whether the people whose predicted untreated earnings change most are the same people whose comparison weights change most, and in which direction. Perfect adverse alignment gives the largest possible upward bias at the stated strengths. The alternative below uses the magnitude inferred for each earnings benchmark and orients it toward a smaller training gain. Each entry scales both benchmark percentages together.', '',
        '| Benchmark | Interval reaches zero, most adverse | Point bound reaches zero, most adverse | Interval reaches zero, observed alignment magnitude | Point bound reaches zero, observed alignment magnitude |',
        '|---|---:|---:|---:|---:|', *alignment_table, '',
        f'The two-year benchmark has an estimated alignment magnitude of {abs(joint.benchmark_rho):.2f} on a 0–1 scale. Across all three boosted-tree splits, the most-adverse point threshold for this benchmark ranges from {pct(all_joint.point_multiple.min())} to {pct(all_joint.point_multiple.max())}. Reassigning folds uses the same people. These values describe split sensitivity. [All benchmark fits](benchmarks.csv)', '',
        '## How the bounds are calculated', '',
        'The observed mean earnings of trainees enter the estimated gain directly. The quantity vulnerable to hidden sorting is what those trainees would have earned without training. We apply the omitted-variable bias bound to this missing mean, treating CPS controls as the population used to learn untreated earnings. The calculation uses the published cross-fitted doubly robust ATT score. It specializes the general bound to the comparison distribution. [Chernozhukov et al., omitted-variable bias in causal machine learning](https://www.nber.org/papers/w30302)', '',
        'Let w be the ratio of the trainee covariate density to the CPS covariate density. It is the estimated membership odds divided by the overall trainee-to-CPS count ratio. Write σ² for mean squared out-of-fold untreated earnings residuals in CPS and ν² for the CPS mean of w². We estimate ν² with the orthogonal score 2 × mean(w among trainees) − mean(w² among controls).', '',
        'Write y for the fraction of previously unexplained CPS earnings variance captured by the hidden factor and d for the fraction of the augmented squared-weight moment attributable to it. With alignment magnitude |ρ|, the largest bias allowed is', '',
        '```text', 'bias bound = |ρ| × sqrt(σ² × ν²) × sqrt(y × d / (1 − d))', '```', '',
        'The identity behind the bound is that omitted bias equals the average, over CPS controls, of the change in predicted untreated earnings times the change in the density ratio. The alignment is the normalized inner product of those two changes. For the observed benchmarks we estimate it from the change in the ATT and the two changes in moments.', '',
        '```text', 'observed alignment = (reduced ATT − full ATT) / sqrt((σ²_reduced − σ²_full) × (ν²_full − ν²_reduced))', '```', '',
        'For observed benchmarks the fractions are y = 1 − σ²(full)/σ²(reduced) and d = 1 − ν²(reduced)/ν²(full). To translate them to a hypothetical factor added to the full model, we multiply both fractions by the same number k. The scenario table also shows what changes when alignment drops from 1 to 0.5. [Other sensitivity scenarios](scenarios.csv)', '',
        f'If the hidden factor has the **same numerical percentage on both scales** and perfect adverse alignment, {pct(main.rv_point)} on each would allow the point estimate to reach zero, and {pct(main.rv_ci)} on each would put zero in the interval. This defines a different comparison from scaling the two unequal past-earnings benchmark percentages together.', '',
        'We form point bounds by adding and subtracting the bias bound. For the 95% interval we use the influence function for each endpoint, including covariance between the estimated training gain and the estimated bias scale. At zero strength this reproduces the original two-sided interval. The intervals condition on the chosen strengths and alignment, including any benchmark values plugged in. Uncertainty in the earnings benchmark calibration is additional. [Model moments and robustness values](full.csv) · [General sensitivity and endpoint inference](https://docs.doubleml.org/stable/guide/sensitivity.html)', '',
        '## How much confidence does this warrant?', '',
        f'The closeness of the {money(main.estimate)} CPS estimate to the experimental benchmark is encouraging. Its precision is limited. The estimated squared-weight moment is {main.nu2:.0f} with a standard error of roughly {main.nu2_standard_error:.0f}. A simple average of estimated squared weights gives {main.plugin_nu2:.0f}. A few highly weighted controls can therefore matter for the sensitivity thresholds as well as for the original estimate. The confidence calculations also rely on overlap and an independent-person sampling approximation. [CPS weight diagnostics](../causal_ml/report.md) · [Untreated comparison](../untreated/report.md)', '',
        'These thresholds quantify assumptions that would permit a zero effect. They give no probability that such a factor exists, and the historical data do not identify its direction. A causal interpretation assumes comparable outcomes, sufficient overlap, and adjustment for all relevant sorting after the hypothetical factor is included. All comparisons are exploratory. We also report the regularized regression and the other original splits so readers can see how the results depend on the fit.', '',
        '## Reproduce', '',
        'Activate the project environment and run `python run_hidden_bias.py` from the repository root. [Sources, model settings and software versions](manifest.json)', '',
    ]
    threshold_plot(joint, directory / 'thresholds.svg')
    (directory / 'report.md').write_text('\n'.join(lines))
