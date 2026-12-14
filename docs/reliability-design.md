# Reliability design and interpretation

## Design status

The simulation specification was fixed before the reliability results were inspected. A two-replication runtime pilot used the same settings; no hyperparameters were adjusted after the pilot. The exercise has 100 replications per design, two learner pairs and five-fold cross-fitting. It is an initial diagnostic study, not proof of reliability in the empirical population.

The empirical perturbation choices were made after observing the first analysis's weight concentration, so they are exploratory. We report all specified perturbations and do not select a preferred result based on closeness to the experimental benchmark.

## Exact data-generating processes

For each replication generate eight independent standard-normal observed features X, an independent standard-normal hidden variable U, an independent standard-normal outcome disturbance epsilon, and a uniform random number V. Only X is supplied to the learners. Treatment is D = 1[V < logistic(L)]. Untreated outcome is Y0 = g + epsilon, treated outcome is Y1 = Y0 + 2, and observed outcome is Y = D*Y1 + (1-D)*Y0. Therefore the true ATT is exactly 2 in every population and sample.

| Scenario | Treatment logit L | Untreated conditional component g |
|---|---|---|
| linear | -1.5 + 0.6 X0 - 0.4 X1 | X0 + X1 + 0.5 X2 |
| nonlinear | -1.5 + 0.9 sin(X0) + 0.6 (X1² - 1) | 2 sin(X0) + (X1² - 1) + 0.5 X2 |
| weak_overlap | -1.5 + 3 [0.9 sin(X0) + 0.6 (X1² - 1)] | Same as nonlinear |
| hidden_confounding | -1.5 + 0.6 X0 - 0.4 X1 + 1.2 U | X0 + X1 + 0.5 X2 + 1.5 U |

Sample size is 1,000. Seeds are 202612140 through 202612239. Each seed is used across scenarios and learners, so comparisons share random inputs where possible; replications within a scenario use distinct seeds. Monte Carlo summaries are computed within each scenario/learner cell, not by treating correlated cells as independent.

Features and outcome scales, treatment prevalence and sample sizes differ from the NSW/CPS data. Consequently these simulations do not estimate the bias or coverage of the specific historical estimate. They examine estimator behavior under transparent conditions. Broader work should vary prevalence, sample sizes, outcome skewness and effect heterogeneity, and include designs calibrated to the application.

## Metrics

- Bias: average estimate minus 2.
- RMSE: square root of the mean squared error relative to 2.
- Coverage: fraction of approximate 95% confidence intervals containing 2.
- Bias MCSE: sample standard deviation of estimation errors divided by the square root of the successful replication count.
- Coverage MCSE: sqrt(coverage*(1-coverage)/successful replications).
- Coverage Wilson interval: a binomial confidence interval that remains nonzero in width at observed 0% or 100% coverage.
- RMSE MCSE: a delta-method approximation based on variability of squared errors.
- Failure rate: failed fits divided by all attempted fits.

Bias, RMSE and coverage are conditional on success; covered_fraction_all_attempts also reports covered intervals divided by every attempted replication. Full run records retain error messages. An observed coverage of 0% or 100% produces zero binomial plug-in MCSE, which does not mean coverage is known exactly. With 100 repetitions, even a favorable result remains a relatively coarse estimate.

## Historical controls

Within each learner's original primary split, rank controls by estimated propensity odds e/(1-e), without using earnings to rank them. Remove the top 1, 5 or 10 controls, retain every treated person, and refit both nuisance models with the same five-fold settings and seed. The new row set produces different folds. These estimates combine sensitivity to removed people and refitting; they are not isolated influence-function effects.

Separately cap control odds at 1, 2 and 5, without refitting. Use the same doubly robust estimating equation with the modified correction weights. The unmodified ATT is the reference. Capping may introduce bias, and deleting controls may worsen support. Neither operation is a causal identification repair. No nominal confidence intervals are attached to these exploratory perturbations.

## Limits

The experimental benchmark is uncertain and shares treated observations with the observational estimates. No independent-estimate test of their difference is valid here. We have not performed formal joint benchmark-gap inference or an unobserved-confounding sensitivity bound for the empirical study. Simulation failure under deliberately hidden confounding demonstrates a mechanism; it does not demonstrate that this exact confounder exists in the historical data.
