# Reliability study: what survives stress testing?

This diagnostic study checks estimator behavior in known-truth simulations and explores influential controls in the historical application. It cannot certify the causal validity of the NSW–CPS comparison.

## Main finding

Reliability depends on the assumptions and on how well these specific fixed learner settings estimate the helper models. A close match to the experimental benchmark is not sufficient. The simulations below assess the current implementation; they do not establish that all linear models or all boosted trees will perform this way.

## Simulation results

We generated 100 independent datasets per scenario, each with 1000 people and a known constant treatment effect of 2.0 outcome units. Both learner pairs used the existing five-fold estimator and fixed settings. The same generated dataset was used for both learners. Units here are synthetic outcome units, not dollars.

| Scenario | Learners | Bias | RMSE | 95% interval coverage | Coverage MCSE | Failures |
|---|---|---:|---:|---:|---:|---:|
| linear | ridge_logit | -0.004 | 0.079 | 98% | 1.4 pp | 0/100 |
| linear | boosting | -0.005 | 0.093 | 96% | 2.0 pp | 0/100 |
| nonlinear | ridge_logit | 1.372 | 1.382 | 0% | 0.0 pp | 0/100 |
| nonlinear | boosting | 0.390 | 0.412 | 30% | 4.6 pp | 0/100 |
| weak_overlap | ridge_logit | 2.066 | 2.075 | 0% | 0.0 pp | 0/100 |
| weak_overlap | boosting | 0.875 | 0.896 | 1% | 1.0 pp | 0/100 |
| hidden_confounding | ridge_logit | 1.425 | 1.431 | 0% | 0.0 pp | 0/100 |
| hidden_confounding | boosting | 1.432 | 1.440 | 0% | 0.0 pp | 0/100 |

## Plain-language findings

In the straightforward linear scenario, intervals covered the known effect in 98% of regularized-model runs and 96% of boosted-tree runs. In the nonlinear scenario, coverage fell to 0% and 30%, respectively. These are results for our fixed settings and designs, not claims about every possible implementation.

For ridge_logit, the estimates after removing and refitting without 1, 5 or 10 highly weighted controls range from $1,246 to $1,302. These are sensitivity results, not a confidence interval.
For boosting, the estimates after removing and refitting without 1, 5 or 10 highly weighted controls range from $1,253 to $2,156. These are sensitivity results, not a confidence interval.

The historical estimate remains provisional. Agreement with the experimental benchmark in one specification did not establish general reliability.


**Bias** is average estimate minus the known effect. **RMSE** measures overall estimation error. **Coverage** is the fraction of intervals containing the known effect; nominal 95% intervals should cover in about 95% of repeated datasets when their conditions hold. MCSE measures simulation noise, not uncertainty in the historical estimate. At 95% coverage, 100 replications give about 2.2 percentage points MCSE.

Bias, RMSE and coverage summarize successful runs; failures are reported explicitly and `simulation_summary.csv` also includes the covered fraction across all attempted runs. No failed run is silently discarded. The summary CSV also reports Wilson binomial confidence limits for coverage and an approximate delta-method RMSE MCSE. Coverage MCSE uses the binomial approximation and can be zero at observed 0% or 100% coverage; this does not imply the true coverage is known exactly.

![Simulation reliability](simulation.png)

## What each scenario tests

- **linear:** linear untreated earnings and a logistic treatment model, with observed confounders and moderate overlap.
- **nonlinear:** nonlinear outcome and treatment relationships; linear models are misspecified.
- **weak_overlap:** the nonlinear design with three times stronger treatment selection on observed variables, reducing comparable controls.
- **hidden_confounding:** the linear design plus an unobserved variable affecting both treatment and earnings. Neither learner receives that variable.

Exact equations and random seeds are in `labor_causal_ml/simulation.py` and `configs/reliability.json`. All potential outcomes differ by exactly 2, so population and sample ATT coincide. The simulations have a different control-to-treated ratio and covariate distribution from the historical application; they are stress tests, not calibrated evidence about its coverage. A larger study should vary sample size, treatment prevalence and effect heterogeneity.

## Historical-data sensitivity

These exploratory checks were chosen after seeing weight concentration in the first analysis. We remove the 1, 5 or 10 controls with the largest original propensity odds and **refit both models**, retaining all training participants. Ranking uses weights, not outcomes. Removing controls changes the available comparison sample and also the fold allocation; the result measures combined sensitivity, not a pure leave-one-out influence function or a corrected causal estimate.

| Learners | Controls removed and models refit | Estimate ($) | Change from original ($) |
|---|---:|---:|---:|
| ridge_logit | 0 | 1,277 | +0 |
| ridge_logit | 1 | 1,273 | -4 |
| ridge_logit | 5 | 1,246 | -30 |
| ridge_logit | 10 | 1,302 | +25 |
| boosting | 0 | 1,797 | +0 |
| boosting | 1 | 2,156 | +360 |
| boosting | 5 | 1,253 | -544 |
| boosting | 10 | 1,446 | -350 |

We separately cap control odds weights at 1, 2 and 5, keeping the original held-out outcome predictions. These stronger caps are exploratory because the earlier 0.95/0.99 propensity caps changed no weights. Capping may introduce bias and cannot repair unobserved confounding. Sensitivity estimates are not assigned nominal confidence intervals.

| Learners | Odds cap | Controls affected | Estimate ($) | Change ($) |
|---|---:|---:|---:|---:|
| ridge_logit | 1 | 0 | 1,277 | +0 |
| ridge_logit | 2 | 0 | 1,277 | +0 |
| ridge_logit | 5 | 0 | 1,277 | +0 |
| boosting | 1 | 34 | 1,520 | -277 |
| boosting | 2 | 10 | 1,599 | -197 |
| boosting | 5 | 3 | 1,779 | -18 |

## What this establishes

A small benchmark gap is not a reliability guarantee. Use simulation coverage to judge how the interval procedure behaves under the stated designs, and empirical perturbations to judge dependence on selected controls. Neither check rules out unobserved confounding in the real data. We do not select a winning learner based on agreement with the experiment.

Formal inference for the experimental-versus-observational gap remains unfinished: the estimates share treated participants and their errors are correlated. External comparison samples (such as PSID), original design review, and broader simulations remain necessary before stronger research claims.

## Reproduce

Run `python run_reliability.py` after installing the project requirements. Outputs include every simulation run, failures, summary statistics, empirical sensitivity results, a figure, and a manifest with settings, versions and code/input hashes. A `--pilot` option runs two replications per scenario into a separate directory and never overwrites the full report.

The implementation follows the [documented ATT score](https://docs.doubleml.org/stable/guide/scores.html#binary-interactive-regression-model-irm). See [our method explanation](../../docs/causal-ml-method.md) and [the original observational report](../causal_ml/report.md).
