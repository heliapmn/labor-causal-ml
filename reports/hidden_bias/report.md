# Could hidden differences explain the CPS earnings estimate?

The boosted-tree CPS estimate is **+$1,797** in annual 1978 earnings, with a conventional 95% interval from +$283 to +$3,310. We asked what it would take for unmeasured differences between the 185 trainees and 15,992 CPS controls to explain this gain. All dollar figures are in 1982 US dollars. [Original estimates](../psid/comparison.csv)

**At the most adverse alignment**, a hidden factor with **4.2% of each of the two strengths measured for past earnings together** would allow the point estimate to reach zero. At **0.65%** of each strength, the 95% sensitivity interval already reaches zero. The first threshold concerns the size of the gain. The second also accounts for sampling uncertainty.

**Using the alignment strength observed for past earnings**, a factor acting in the opposite direction would need **36.7%** of each benchmark strength to allow a zero point estimate, or **6.5%** to bring zero into the interval. The data reveal how past earnings behaved. The direction and alignment of a genuinely hidden factor remain assumptions.

![Thresholds for the point estimate and confidence interval under two alignment assumptions](thresholds.svg)

## What counts as a strong hidden factor?

Imagine an unrecorded difference in local job opportunities. It could exaggerate the training gain if it helped predict what people would earn without training **and** was more prevalent among trainees than among otherwise comparable CPS controls. We measure the first strength as a share of unexplained earnings variation in CPS. We measure the second through the weights needed to make CPS controls resemble trainees. A stronger sorting factor can change those weights more.

To put those strengths on a familiar scale, we withheld each year of past earnings and then both years together. Each reduced model used the same people and training folds as the full model. The two percentages measure the extra information recovered when the omitted earnings are added back.

| Earnings omitted | Estimated gain with those earnings omitted | Share of residual earnings variation explained | Share of full squared-weight moment gained |
|---|---:|---:|---:|
| 1974, with 1975 retained | +$1,347 | 3.8% | 13.5% |
| 1975, with 1974 retained | +$1,153 | 8.5% | 34.1% |
| 1974 and 1975 together | −$3,682 | 41.7% | 73.1% |

For both years together, the two benchmark strengths are 41.7% and 73.1%. Taking 4.2% of each means a hidden factor would need to explain about **1.7% of remaining CPS earnings variation** and account for **3.0% on the weighting scale**, if the two changes line up in the most damaging way. These are fractions of variation, measured on two different scales.

With both earnings years withheld, the estimate moved from +$1,797 to −$3,682. That change points downward. A hidden difference that explains away the published positive estimate would instead have to be biasing it upward.

## How much does alignment matter?

Alignment describes whether the people whose predicted untreated earnings change most are the same people whose comparison weights change most, and in which direction. Perfect adverse alignment gives the largest possible upward bias at the stated strengths. The alternative below uses the magnitude inferred for each earnings benchmark and orients it toward a smaller training gain. Each entry scales both benchmark percentages together.

| Benchmark | Interval reaches zero, most adverse | Point bound reaches zero, most adverse | Interval reaches zero, observed alignment magnitude | Point bound reaches zero, observed alignment magnitude |
|---|---:|---:|---:|---:|
| 1974, with 1975 retained | 5.0% | 31.8% | 60.2% | 310.9% |
| 1975, with 1974 retained | 2.1% | 13.3% | 41.6% | 180.9% |
| 1974 and 1975 together | 0.65% | 4.2% | 6.5% | 36.7% |

The two-year benchmark has an estimated alignment magnitude of 0.10 on a 0–1 scale. Across all three boosted-tree splits, the most-adverse point threshold for this benchmark ranges from 3.3% to 4.2%. Reassigning folds uses the same people. These values describe split sensitivity. [All benchmark fits](benchmarks.csv)

## How the bounds are calculated

The observed mean earnings of trainees enter the estimated gain directly. The quantity vulnerable to hidden sorting is what those trainees would have earned without training. We apply the omitted-variable bias bound to this missing mean, treating CPS controls as the population used to learn untreated earnings. The calculation uses the published cross-fitted doubly robust ATT score. It specializes the general bound to the comparison distribution. [Chernozhukov et al., omitted-variable bias in causal machine learning](https://www.nber.org/papers/w30302)

Let w be the ratio of the trainee covariate density to the CPS covariate density. It is the estimated membership odds divided by the overall trainee-to-CPS count ratio. Write σ² for mean squared out-of-fold untreated earnings residuals in CPS and ν² for the CPS mean of w². We estimate ν² with the orthogonal score 2 × mean(w among trainees) − mean(w² among controls).

Write y for the fraction of previously unexplained CPS earnings variance captured by the hidden factor and d for the fraction of the augmented squared-weight moment attributable to it. With alignment magnitude |ρ|, the largest bias allowed is

```text
bias bound = |ρ| × sqrt(σ² × ν²) × sqrt(y × d / (1 − d))
```

The identity behind the bound is that omitted bias equals the average, over CPS controls, of the change in predicted untreated earnings times the change in the density ratio. The alignment is the normalized inner product of those two changes. For the observed benchmarks we estimate it from the change in the ATT and the two changes in moments.

```text
observed alignment = (reduced ATT − full ATT) / sqrt((σ²_reduced − σ²_full) × (ν²_full − ν²_reduced))
```

For observed benchmarks the fractions are y = 1 − σ²(full)/σ²(reduced) and d = 1 − ν²(reduced)/ν²(full). To translate them to a hypothetical factor added to the full model, we multiply both fractions by the same number k. The scenario table also shows what changes when alignment drops from 1 to 0.5. [Other sensitivity scenarios](scenarios.csv)

If the hidden factor has the **same numerical percentage on both scales** and perfect adverse alignment, 2.3% on each would allow the point estimate to reach zero, and 0.36% on each would put zero in the interval. This defines a different comparison from scaling the two unequal past-earnings benchmark percentages together.

We form point bounds by adding and subtracting the bias bound. For the 95% interval we use the influence function for each endpoint, including covariance between the estimated training gain and the estimated bias scale. At zero strength this reproduces the original two-sided interval. The intervals condition on the chosen strengths and alignment, including any benchmark values plugged in. Uncertainty in the earnings benchmark calibration is additional. [Model moments and robustness values](full.csv) · [General sensitivity and endpoint inference](https://docs.doubleml.org/stable/guide/sensitivity.html)

## How much confidence does this warrant?

The closeness of the +$1,797 CPS estimate to the experimental benchmark is encouraging. Its precision is limited. The estimated squared-weight moment is 124 with a standard error of roughly 81. A simple average of estimated squared weights gives 191. A few highly weighted controls can therefore matter for the sensitivity thresholds as well as for the original estimate. The confidence calculations also rely on overlap and an independent-person sampling approximation. [CPS weight diagnostics](../causal_ml/report.md) · [Untreated comparison](../untreated/report.md)

These thresholds quantify assumptions that would permit a zero effect. They give no probability that such a factor exists, and the historical data do not identify its direction. A causal interpretation assumes comparable outcomes, sufficient overlap, and adjustment for all relevant sorting after the hypothetical factor is included. All comparisons are exploratory. We also report the regularized regression and the other original splits so readers can see how the results depend on the fit.

## Reproduce

Activate the project environment and run `python run_hidden_bias.py` from the repository root. [Sources, model settings and software versions](manifest.json)
