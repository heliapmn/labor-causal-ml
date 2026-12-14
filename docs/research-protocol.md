# Research protocol

Date: 2 December 2026. Status: prospective working specification; not an external preregistration.

## 1. Scope and contribution

Study the reliability of causal ML for job-training evaluation. The primary contribution sought is an empirical and simulation-based account of when flexible adjustment remains credible, becomes unstable, or fails. Novelty must be assessed against the literature before presenting this as original research.

The historical NSW data provide an accessible initial benchmark. They do not establish effects of current German labor-market programs. A larger or contemporary application is a possible extension after checking access, documentation, and time requirements.

## 2. Data and estimands

Start with the Dehejia–Wahba NSW subset, which includes two years of prior earnings, then join NSW treated observations separately to CPS and PSID comparison samples. Verify source documentation and sample construction before estimating effects. Treat the full LaLonde experimental sample as a separate robustness application because its available covariates differ.

Outcome: 1978 earnings in the source units. Main observational estimand: average treatment effect on the treated (ATT) for the NSW-treated target population. Do not silently substitute the ATE of a mixed NSW/CPS population.

Estimate the experimental treatment-control earnings contrast with uncertainty. Random assignment supports a population treatment-effect interpretation under the documented design; it does not make the finite-sample benchmark an error-free ground truth. Review assignment, compliance, and subset selection before deciding whether the estimate is properly described as an effect of assignment or receipt.

Observational comparisons require consistency, conditional exchangeability, and adequate control support for the treated covariate distribution. These assumptions are substantive and cannot be established by predictive accuracy or covariate balance alone. Account for the shared treated observations when quantifying uncertainty in observational-versus-experimental differences.

## 3. Estimation sequence

1. Audit data: column schema, binary indicators, sample counts, nonfinite values, earnings distributions, and duplicates. Investigate duplicate rows before deciding whether they reflect distinct individuals; do not delete them automatically.
2. Reproduce descriptive statistics and the experimental contrast.
3. Estimate transparent comparison methods: unadjusted differences, outcome-regression ATT, and propensity-weighted ATT.
4. Implement a cross-fitted doubly robust ATT estimator with regularized and tree-based nuisance models. Keep all preprocessing and hyperparameter selection within the training folds. Preserve treatment balance across folds.
5. Report point estimates, valid standard errors under stated conditions, confidence intervals, and sensitivity to repeated sample splits. Split variability is not a substitute for sampling uncertainty.
6. Diagnose support using propensity distributions, covariate balance, effective sample sizes, and the largest weights. Report raw and stabilized diagnostics explicitly.

For treatment D, outcome Y, covariates X, propensity e(X), control outcome regression m0(X), and treatment prevalence p, the ATT score is:

    [D * (Y - m0(X)) - (1-D) * e(X)/(1-e(X)) * (Y - m0(X))] / p

The corresponding centered influence function subtracts D * ATT / p. Implementations and inference must be checked against a trusted reference and simulation before empirical use. Avoid treating the uncentered score variance as the correct ATT influence-function variance.

## 4. Robustness and inference

Specify candidate models and primary settings before inspecting benchmark agreement. Report all planned comparison samples, including failures. Do not choose the best-looking sample or seed.

Assess weight truncation and support restriction as sensitivity analyses. Restricting the population changes the estimand; propensity clipping can introduce bias and is not a cure for absent overlap. Label these results separately from the original ATT.

For benchmark-gap inference, jointly resample shared treated observations and the relevant control groups, respecting available assignment or sampling structure. Refit nuisance models in each resample if using bootstrap inference. Check feasibility and finite-sample behavior before selecting a final procedure.

The observational benchmark gap is a discrepancy between two uncertain estimates, not measured estimator bias. Bias and confidence-interval coverage can be evaluated directly only in simulations with known truth.

## 5. Simulation study

Vary overlap strength, outcome nonlinearity, sample size, treatment-effect heterogeneity, and omitted confounding separately. Define population ATT for each design analytically or through an independent, very large Monte Carlo population.

Compare bias, RMSE, confidence-interval coverage, interval width, effective sample size, and numerical failures. Report Monte Carlo standard errors and failure rates rather than silently dropping failed replications. Set the replication count after a runtime pilot, targeting useful precision for coverage estimates.

Include a favorable design to check recovery, a weak-overlap design to test instability, and an unobserved-confounding design demonstrating the limits of adjustment. Flexible ML cannot eliminate bias from unmeasured confounding by itself.

## 6. Optional heterogeneity and policy extension

Consider honest causal forests and capacity-constrained policy learning only after the core study works. The initial experimental sample is small, so individual-level targeting and subgroup rankings may be poorly supported.

Use independent evaluation or nested sample splitting for any learned policy. Compare its out-of-sample value with transparent policies, report uncertainty, and distinguish statistical ranking from operational deployment. Do not claim welfare improvements without defining costs, objectives, and the target population. Historical subgroup effects must not be presented as reliable recommendations for current individuals.

## 7. Engineering and communication

Planned package: data acquisition and validation; nuisance fitting and cross-fitting; ATT estimation and diagnostics; simulation; figure generation. Planned tests: score identities, no train-test leakage, recovery under known designs, and informative rejection of invalid input.

Save machine-readable tables and run manifests alongside figures. Include a short guided notebook for readers with economics training and basic Python. Produce a paper-style report only after verified empirical runs, clearly distinguishing completed findings from proposed extensions.

## 8. Milestones

1. Verified data and reproduced experimental benchmark.
2. Validated estimation pipeline and observational comparisons.
3. Simulation evidence and robustness analysis.
4. Research report, figures, documentation, and tested installation.
5. GitHub publication to the user's selected repository.

The [experimental benchmark](../reports/benchmark.md) uses a documented mirrored dataset. The [first CPS comparison](../reports/causal_ml/report.md) uses cross-fitted DR ATT with two learner pairs, three splits, weight diagnostics and cap sensitivities. We fixed the settings in `configs/causal_ml.json` before the empirical run. The extensions below cover the initial simulation study, PSID analysis and formal tests of the differences. Original-source row-level verification, deeper assignment and compliance review, and simulations varying sample size and treatment-effect heterogeneity remain open.


## Reliability extension (14 December 2026)

The first diagnostic simulation uses 100 replications per design, n=1,000, a constant true ATT of 2, four data-generating processes, and the two existing learner pairs with unchanged tuning and five folds. Settings are in `configs/reliability.json` and were fixed before this reliability run. A two-replication pilot checked runtime only and did not lead to tuning changes. The simulation tests linear and nonlinear relationships, weak overlap, and hidden confounding. Failures are retained and reported. This replaces the earlier simulation-only unit check with an initial research diagnostic, but does not complete the broader design varying sample size and heterogeneous effects.

Empirical removals of 1, 5 and 10 heavily weighted controls and odds caps of 1, 2 and 5 are exploratory analyses motivated by previously observed concentration. They are not prospectively registered evidence. Removal refits the models and changes fold allocation. No hypothesis test of benchmark agreement is claimed. See `reports/reliability/report.md`.

## Full PSID1 comparison

We repeated the CPS analysis with the 2,490 untreated people in PSID1 and the same 185 NSW trainees. The model settings, split seeds, outcome, baseline features and target are shared with the earlier analysis. Refit-by-deletion and capped-weight checks follow the choices documented for CPS. Estimates for the two surveys share the treated sample. The comparison of their magnitudes is descriptive. [PSID report](../reports/psid/report.md)

## Paired tests across the three sources

We specified this extension after seeing the point estimates and influence diagnostics. For each of the two published learners we test CPS minus experiment, PSID minus experiment, and PSID minus CPS. The original primary split supplies the main results. We repeat the calculations on the other two original splits to show sensitivity to fold assignment.

We align observations across estimates and center their influence contributions within each of the four source groups, keeping group counts fixed. We use 100,000 Gaussian draws and the largest absolute standardized gap to test the joint null of six zero differences. The same procedure gives two-sided family-wise adjusted p-values and simultaneous 95% intervals. The missing household and survey-design information limits inference to the stated independent-row sampling model. [Paired gap report](../reports/gaps/report.md)

As a sensitivity check, we jointly resample trainees across estimates, independently resample each control group, and refit both learners for each survey. We keep all copies of the same original row in its assigned fold. We report the middle 95% of the resulting gaps for each comparison. Interpreting a discrepancy as causal bias would require stronger assumptions about the benchmark, selection, and overlap. [Full-refit report](../reports/gaps/refits/report.md)

## Pre-training earnings placebo

We ask whether the same estimators find an earnings difference before anyone was assigned to training. We use `re74` as the outcome, retain the original trainees and controls, and exclude all earnings variables from predictors. The primary models use the historical Black and Hispanic indicators. A retrospective sensitivity check adds age, schooling, marital status, and degree status, whose recorded values may postdate the earnings period. We retain the original learners, folds and seeds. We report individual 95% intervals against zero and paired intervals across the six differences within each specification and split.

The test was motivated by the 1978 results and earlier balance diagnostics. The NSW subset selection and the difference between assignment-relative and calendar-year earnings affect its interpretation. The 1978 model had access to earnings history that the placebo must withhold. [Placebo report](../reports/placebo/report.md) · [Study of the underlying records](https://doi.org/10.1016/j.jeconom.2004.04.011)

## Untreated comparison in 1978

We take the 260 randomized NSW controls as the target and compare them separately with the untreated CPS1 and PSID1 samples. The outcome is 1978 earnings in 1982 US dollars. No member of these comparisons received NSW training. We apply the same eight predictors, two learner pairs, and three split seeds used for the trainees. A residual earnings difference measures how well the survey comparison reproduces earnings for this untreated NSW group. Transfer to the 185 trainees is a separate assumption. [Smith and Todd (2005)](https://doi.org/10.1016/j.jeconom.2004.04.011)

Within each survey, learner, and split, we rank controls by their original held-out odds of belonging to the NSW group. We remove the highest-ranked 1, 5, and 10 survey controls, keep all NSW controls, and refit both models with each remaining person in their original fold. We compare these changes with the weight shares carried by the removed controls. On the primary split, we also remove 10 survey controls chosen at random to see how much an ordinary deletion moves the estimates. The deletion exercises describe sensitivity to the available controls. [Untreated comparison](../reports/untreated/report.md) · [Random deletions](../reports/untreated/random/report.md)

## Unmeasured confounding in the CPS estimate

We use the original CPS boosted-tree ATT and split as the primary estimate. We repeat the analysis with regularized regression and on the two other published splits. This exploratory extension followed the placebo and influence checks. We use held-out predictions to bound omitted-variable bias in the mean untreated earnings of the trainees. The calculation measures explanatory strength for untreated earnings and for the density ratio that reweights CPS controls to the trainee population. [General omitted-variable bias framework](https://www.nber.org/papers/w30302)

We refit both models without each year of prior earnings and without both years, preserving the original folds. We use the gain from restoring these variables to calibrate hypothetical confounding beyond the full specification. For each benchmark, we scale both explanatory fractions by a common multiple and find where the lower point bound or the lower end of the two-sided 95% confidence envelope first reaches zero. We compare perfect adverse alignment with adverse alignment of the magnitude estimated for the observed omitted variables. Pointwise inference treats these strengths and alignments as fixed. [CPS sensitivity analysis](../reports/hidden_bias/report.md)
