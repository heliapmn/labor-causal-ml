# Does the job-training earnings gain hold with PSID controls?

With the full Panel Study of Income Dynamics (PSID1) comparison group, the estimated average 1978 earnings gain for the same 185 NSW trainees is $2,209 using regularized regression and $2,192 using boosted trees. Both primary estimates are positive and larger than their CPS counterparts. The PSID controls provide fewer close comparisons, which makes the precise gains uncertain.

| Comparison | Model | Estimated gain | Approximate 95% interval |
|---|---|---:|---:|
| NSW | Randomized difference in means | +$1,794 | $479 to $3,109 |
| CPS1 | Regularized regression | +$1,277 | $9 to $2,544 |
| CPS1 | Boosted trees | +$1,797 | $283 to $3,310 |
| PSID1 | Regularized regression | +$2,209 | $404 to $4,014 |
| PSID1 | Boosted trees | +$2,192 | −$341 to $4,725 |

![Estimates and approximate 95% intervals by group](effects.svg)

Trainees averaged $1,532 in 1975, before training, while the 2,490 PSID controls averaged $19,063. By 1978, average earnings were $6,349 and $21,554, giving a raw difference of −$15,205. Historical earnings are expressed in 1982 US dollars. [Source documentation](https://vincentarelbundock.github.io/Rdatasets/doc/camerondata/nswproject.html)

## How much evidence comes from comparable controls?

These diagnostics use the primary split. Effective sample size describes how concentrated the control weights are. It equals the actual control count when everyone receives equal weight.

| Model | Effective controls, CPS | Effective controls, PSID | PSID weight on top 10 controls | PSID estimate after removing those 10 and refitting |
|---|---:|---:|---:|---:|
| Regularized regression | 426.4 | 47.3 | 40% | +$916 |
| Boosted trees | 90.5 | 17.6 | 66% | +$669 |

Removing controls also changes the training folds. These refits show sensitivity to the available comparison group. Their spread measures a different source of variation from the sampling intervals above.

| Model | PSID estimate across three splits | Largest absolute standardized difference after weighting |
|---|---:|---:|
| Regularized regression | +$2,023 to +$2,209 | 0.21 (hisp) |
| Boosted trees | +$1,618 to +$2,192 | 0.21 (hisp) |

## Design and interpretation

The only intended design change from the CPS study was the source of the untreated comparison group. We retained the same NSW trainees, eight baseline covariates, cross-fitted doubly robust ATT score, two model pairs, five folds, three seeds, and published hyperparameters. The 260 randomized controls enter only the experimental benchmark of +$1,794. [Method](../../docs/causal-ml-method.md) · [Settings](../../configs/causal_ml.json)

Each model estimates what trainees would have earned without training. That requires adequate controls for the trainees and comparability of untreated outcomes given the recorded characteristics. Differences in earnings measurement, local labor markets, or unobserved selection could affect the comparison. [Smith and Todd (2005)](https://doi.org/10.1016/j.jeconom.2004.04.011)

The intervals use the existing independent-observation approximation and omit PSID survey-design adjustments. The boosted-tree PSID interval includes zero. Since all three comparisons share trainees and the experimental benchmark has sampling uncertainty, the differences between point estimates are descriptive. A formal test of equivalence would require an explicit equivalence margin and joint uncertainty for the differences.

## Reproduce the comparison

From the repository root, activate the Python environment described in the README and run `python run_psid.py`. The command uses the published CPS results and the full 2,490-person PSID1 group. It verifies the source bytes, then regenerates the PSID tables, this report and the figure. The run manifest records file hashes, data sources and software versions. [Manifest](manifest.json) · [Full PSID sample documentation](https://vincentarelbundock.github.io/Rdatasets/doc/DAAG/psid1.html)

The [estimate table](estimates.csv) also contains the unadjusted, outcome-regression-only and normalized weighting estimates. The [weight diagnostics](diagnostics.csv), [covariate balance](balance.csv), [sensitivity results](sensitivity.csv), and [fold counts](fold_audit.csv) provide the detailed checks.
