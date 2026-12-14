# Cross-fitted causal ML: NSW training participants versus CPS controls

This is the first observational analysis, not a completed causal identification study.

## What we did

We compared the same 185 NSW training participants with 15,992 CPS controls. The 260 experimental controls were excluded from all observational fitting and used only for the benchmark. Inputs were age, education, historical race/ethnicity indicators, marital status, no-degree status, and 1974/1975 earnings. The outcome was 1978 real earnings.

Each person received predictions from models trained without that row. Outcome regressions used only training-fold controls; propensity models used both groups. The target is the ATT for the NSW-treated population, not the ATE of the combined sample.

## Results for the prespecified primary split

| Learners | Estimator | Estimate ($) | Approximate 95% interval ($) |
|---|---|---:|---|
| — | Experimental benchmark | 1,794 | [479, 3,109] |
| none | Raw observational difference | -8,498 | [-9,641, -7,354] |
| ridge_logit | DR ATT | 1,277 | [9, 2,544] |
| ridge_logit | Outcome regression ATT | 689 | Not computed |
| ridge_logit | Normalized IPW ATT | 1,117 | Not computed |
| boosting | DR ATT | 1,797 | [283, 3,310] |
| boosting | Outcome regression ATT | 1,203 | Not computed |
| boosting | Normalized IPW ATT | 1,471 | Not computed |

Outcome-only and normalized IPW estimates are diagnostic baselines. Their uncertainty was not estimated; we do not attach naive standard errors that ignore model fitting.

![Effect estimates](effects.png)

## Reliability checks

| Learners | Effective control sample size | Largest control weight share | Sum of weights / treated count |
|---|---:|---:|---:|
| ridge_logit | 426.4 | 0.5% | 1.01 |
| boosting | 90.5 | 5.8% | 1.04 |

A large original control sample can still have a much smaller effective sample after weighting. Extreme weights and remaining covariate imbalance weaken confidence in observational comparisons. Weight sums far from the treated count indicate finite-sample instability or poor calibration. These diagnostics cannot establish exchangeability.

![Balance before and after weighting](balance.png)

## Sensitivity to the sample split

| Learners | Lowest DR estimate ($) | Highest DR estimate ($) |
|---|---:|---:|
| ridge_logit | 1,267 | 1,281 |
| boosting | 1,552 | 1,797 |

All three seeds are reported in `estimates.csv`; none was selected for closeness to the benchmark. This range describes sensitivity to splitting, not a confidence interval. The primary interval is for the prespecified first split; no repeated-split pooled interval is claimed.

## Propensity-cap sensitivity

The main estimator does not clip propensities. The separate sensitivity analysis caps propensities at 0.95 and 0.99 using the same held-out predictions. This can introduce bias and does not repair absent overlap. No people are removed and no new target population is defined.

| Learners | Upper cap | Changed control weights | ATT ($) |
|---|---:|---:|---:|
| ridge_logit | 0.95 | 0 | 1,277 |
| ridge_logit | 0.99 | 0 | 1,277 |
| boosting | 0.95 | 0 | 1,797 |
| boosting | 0.99 | 0 | 1,797 |

Neither cap changed any control weight in these runs. This sensitivity check was inactive and provides no additional evidence of robustness to influential observations.

## How to interpret these results

The raw observational difference combines treatment effects and selection differences. The adjusted estimates rely on comparable controls and on the recorded characteristics being sufficient to remove selection bias. Unrecorded motivation, health, local labor conditions, or selection into the comparison source can violate that assumption.

The DR intervals use the centered ATT influence function and an iid-mixture, asymptotic approximation. They require adequate nuisance estimation and overlap; they are provisional in this small treated sample and are not survey-design-based CPS intervals. The historical comparison data do not include survey design information for this analysis. Correct code does not establish that the identifying assumptions hold.

The experimental estimate is itself uncertain. Because estimates share the 185 treated people, their differences are correlated. We report no significance test or confidence interval for the gap, and do not call the gap measured bias. Apparent benchmark agreement does not prove validity.

## Reproduction and sources

Run `python run_causal_ml.py` in the documented environment. `configs/causal_ml.json` fixes the learners, five folds, three seeds, and cap sensitivities before the empirical run. No model or hyperparameter selection used the experimental benchmark. All settings and input/code checksums are saved in `manifest.json`.

- [CPS comparison data documentation](https://vincentarelbundock.github.io/Rdatasets/doc/causaldata/cps_mixtape.html).
- [NSW data documentation](https://vincentarelbundock.github.io/Rdatasets/doc/causaldata/nsw_mixtape.html).
- [DoubleML ATT score documentation](https://docs.doubleml.org/stable/guide/scores.html#binary-interactive-regression-model-irm).
- [Chernozhukov et al. (2018)](https://academic.oup.com/ectj/article/21/1/C1/5056401).

Raw data and individual predictions are excluded from Git. Identical numeric rows are retained because there are no verified person identifiers with which to establish duplicate people. Cross-fitting is at row level; unidentified repeated people, if present, would require grouped splitting.

Next research steps: extend to PSID, review historical sample construction and causal assumptions, and conduct a larger simulation study of bias and coverage. The included deterministic and simulated checks validate implementation; they are not that full research study.
