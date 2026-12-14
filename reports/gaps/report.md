# How different are the CPS, PSID and experimental earnings estimates?

The overall test gave **p = 0.564**. If the underlying earnings estimates agreed across all three sources and both models, sampling variation alone would produce a largest standardized gap at least this big about 56% of the time under our assumptions. At the 5% threshold, 0 of the six comparisons show a detectable difference.

The boosted-tree CPS estimate comes within $2 of the experiment. Its simultaneous 95% interval allows a gap from −$1,555 to $1,559. The regularized model estimates that switching from CPS to PSID raises the estimated gain by $932. That gap could plausibly range from −$926 to $2,790. Even the direction is uncertain.

## Six paired comparisons

All figures are differences between estimated average gains in annual 1978 earnings, in 1982 US dollars. A positive gap means the first comparison group gives a larger estimate. Intervals and p-values below account for examining all six comparisons together.

| Model | Difference | Estimated gap | Simultaneous 95% interval | Adjusted p |
|---|---|---:|---:|---:|
| Regularized regression | CPS − experiment | −$518 | −$1,691 to $656 | 0.666 |
| Regularized regression | PSID − experiment | +$415 | −$1,627 to $2,457 | 0.965 |
| Regularized regression | PSID − CPS | +$932 | −$926 to $2,790 | 0.564 |
| Boosted trees | CPS − experiment | +$2 | −$1,555 to $1,559 | 1.000 |
| Boosted trees | PSID − experiment | +$398 | −$2,661 to $3,457 | 0.993 |
| Boosted trees | PSID − CPS | +$396 | −$2,708 to $3,499 | 0.994 |

![Point estimates and simultaneous 95% intervals for the six paired gaps](gaps.svg)

## Why the comparisons are paired

All five estimates use the same 185 trainees. Their observed average earnings enter each estimate and cancel in a difference. The trainees’ baseline characteristics still influence our predictions of their earnings without training. We align their contributions across estimates and use the same source-specific variation wherever a group is reused. The experimental controls (260), CPS controls (15,992) and PSID controls (2,490) form three distinct comparison samples. [Original point estimates](../psid/comparison.csv)

The PSID controls account for 85% of the estimated sampling variance of the PSID–CPS gap for boosted trees and 88% for regularized regression. The earlier analysis found that ten PSID controls carried about two-thirds of the boosted model’s control weight. This helps explain why the large CPS sample still leaves a wide interval for the difference. [Variance by source](variance_components.csv) · [PSID weight diagnostics](../psid/report.md)

## Test and uncertainty

The primary analysis uses the published five-fold split and model settings. We compute each estimate’s first-order contribution per person and center it within its source. We sum the four source covariance matrices conditional on their sample sizes. For each gap, its variance includes the covariance of the two estimates. Marginal standard errors can therefore differ slightly from the earlier pooled-sample estimates. [Source contributions](variance_components.csv)

For the global test, the null says all six population gaps are zero. Under this null we simulate the largest absolute standardized gap using their joint Gaussian distribution and its estimated covariance. The global p-value measures how often sampling variation in this approximation yields a maximum at least as large as the observed maximum. The same distribution supplies a simultaneous critical value and an adjusted p-value for each gap. See the [run manifest](manifest.json), [individual and simultaneous results](contrasts.csv), and [multiplier-inference reference](https://doi.org/10.1214/13-AOS1161).

We specified this test after seeing the point estimates and influence checks. Applying it to the two other published fold splits gave overall p-values of 0.650, 0.673. [All splits](contrasts.csv)

## Scope of the conclusion

Inference assumes independent people within and across the distinct source groups, apart from the shared trainees and deliberate reuse of a group across models. We lack survey design and clustering variables for a design-based variance estimate. The approximation also relies on adequate overlap and sufficiently accurate prediction of untreated earnings and sample membership. The earlier reliability study found sensitivity to a few controls and poor interval coverage in some simulation designs. [Reliability study](../reliability/report.md)

A high p-value leaves equality and a range of economically relevant differences consistent with these data. Establishing agreement to a particular dollar tolerance would require a stated equivalence margin and sufficiently narrow intervals. Causal interpretation also requires credible identification for the observational comparisons.

The primary intervals use an approximation based on the fitted models. We also redrew people and trained the models again, allowing influential survey controls to appear several times in one sample and disappear from another. [Results of resampling and retraining](refits/report.md)

## Reproduce

With the repository environment active, run `python run_gap_inference.py`. The command reconstructs predictions from checksum-verified sources, checks the estimates against the published tables, and generates the results and figure. Run `python run_gap_refits.py` to reproduce the resampling check.
