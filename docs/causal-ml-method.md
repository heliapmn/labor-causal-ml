# How our causal ML analysis works

## The question

Among NSW training participants, what was the average effect of training on 1978 earnings? This is the **average treatment effect on the treated (ATT)**.

The experimental benchmark compares trainees with randomized controls. We also compare the same 185 trainees with two observational groups, CPS and PSID, in separate analyses. People in those surveys can differ substantially from the trainees before treatment.

## Two helper models

1. The outcome model learns expected earnings without training, using controls only.
2. The propensity model uses both groups to estimate how likely a given baseline profile is to come from the trainees in that combined sample.

Both use eight baseline variables: age, education, Black and Hispanic indicators as coded in the historical data, marital status, no-degree status, and 1974/1975 earnings. Neither uses the outcome as a feature. Dataset labels and row identifiers are excluded. Historical covariates are used for retrospective adjustment; this is not a system for allocating training to individuals.

The sample-membership propensity depends on how this dataset was constructed. Do not interpret it as a population probability of voluntarily enrolling in job training.

## Cross-fitting

Split the combined sample into five groups while preserving treatment proportions. Fit the models on four groups and predict the fifth. Rotate until each row has a held-out prediction. Standardization is inside the regression pipelines and therefore fit only on training rows. No tuning or early-stopping validation uses held-out rows. The primary models and settings were fixed before this run, not chosen for agreement with the experiment.

We run two pairs of helper models:

- Standardized ridge regression and standardized logistic regression.
- Histogram gradient boosting regression and classification, with shallow trees and fixed regularization.

## Double robustness

Start with the participants' average actual earnings minus their average predicted earnings without training. Then subtract a correction based on prediction errors among controls. Give more correction weight to controls with characteristics resembling the training participants.

Writing `D` for treatment, `Y` for earnings, `m0` for predicted untreated earnings, and `e` for the propensity:

```text
ATT = sum[D * (Y - m0) - (1-D) * e/(1-e) * (Y - m0)] / sum(D)
```

This is the unnormalized doubly robust ATT estimator. The separate IPW comparison normalizes control weights; it is deliberately labeled as a different estimator. The main DR correction does not normalize the odds weights.

The estimator can be consistent when either the propensity or outcome model is consistently estimated, subject to identification, overlap and regularity conditions. This does not guarantee small-sample accuracy. Valid standard errors require additional nuisance convergence conditions; a correct model on one side alone is not a blanket guarantee for the reported intervals.

## Uncertainty

The centered influence function used in the code is:

```text
phi = [D * (Y - m0 - ATT) - (1-D) * e/(1-e) * (Y - m0)] / mean(D)
SE = sqrt(mean(phi**2) / n)
approximate 95% interval = ATT +/- 1.96 * SE
```

The centering term is `D * ATT / mean(D)`, not simply `ATT`. This accounts for estimating the treated prevalence. The implementation is checked against the documented ATT score and Jacobian, exact artificial populations, and a fitted-model simulation.

Inference uses an iid-mixture asymptotic approximation, not the original CPS survey design. Intervals are provisional when overlap is weak, nuisance models are inaccurate, or the treated sample is small. They do not measure uncertainty from unobserved confounding.

The primary seed is 20261214. Seeds 20261215 and 20261216 show sensitivity to splitting; the full range is reported without choosing a winner. We do not present that range as a confidence interval or claim an aggregated repeated-split estimate.

## Checks that accompany the estimate

- Effective sample size and concentration of control weights.
- Distribution of held-out propensity predictions in each group.
- Standardized baseline differences before and after weighting.
- Changes when large propensities are capped at 0.95 and 0.99.
- An audit showing each held-out fold is disjoint from its training set.

The main estimator performs no clipping. Caps are a separate sensitivity exercise that can introduce bias; they do not create missing comparable people. Baseline balance and predictive performance cannot prove that all confounding has been removed.

## Comparing the three sources

Every estimate starts with the same average observed earnings for trainees. When we subtract two estimates, that average cancels exactly. The gap tells us how much the two methods disagree about what those trainees would have earned without training. Trainee characteristics still matter because the models use them to predict those missing earnings.

For each learner we calculate CPS minus experiment, PSID minus experiment, and PSID minus CPS. The paired test keeps each person's contributions together wherever they are used. It accounts for examining all six differences at once. We also resample people and refit the models to see how sensitive the gaps are to the people selected. [Paired comparisons](../reports/gaps/report.md) · [Refit sensitivity](../reports/gaps/refits/report.md)

We assume the recorded variables are sufficient to make untreated earnings comparable across sample sources and that controls cover the treated population's relevant covariate support. Selection on unobserved motivation or other missing factors can invalidate the causal interpretation. Random assignment, compliance, and historical subset construction require further literature review before strong claims about the application.

## References

- [DoubleML: binary interactive regression model and ATT score](https://docs.doubleml.org/stable/guide/scores.html#binary-interactive-regression-model-irm).
- [Chernozhukov et al. (2018), Double/debiased machine learning](https://academic.oup.com/ectj/article/21/1/C1/5056401).
