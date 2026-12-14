# What happens if we remove ten survey controls at random?

We compared the effect of removing the ten highest-weighted controls with the effect of removing ten controls selected uniformly at random. Each change below is relative to the original earnings gap on the primary split, in 1982 US dollars.

| Survey | Model | Change after top-ten removal | Median size of a random change | 95th percentile of random change sizes | Random changes at least as large as the top-ten change |
|---|---|---:|---:|---:|---:|
| CPS1 | Regularized regression | +$93 | $1 | $11 | 0 of 99 |
| CPS1 | Boosted trees | +$147 | $24 | $59 | 0 of 99 |
| PSID1 | Regularized regression | −$1,510 | $5 | $56 | 0 of 99 |
| PSID1 | Boosted trees | −$1,546 | $81 | $197 | 0 of 99 |

For each survey we drew 99 sets of ten distinct survey rows. Both learners used the same sets. Every refit retained all 260 NSW controls and kept each remaining survey control in its original fold. We refit the earnings and group-membership models from scratch. The same procedure was used for the highest-weighted controls.

The last three columns use the absolute dollar change so that increases and decreases both count as movement. The frequencies describe how these particular fitted models react to deleting observations. They depend on the random sets and carry Monte Carlo uncertainty.

Run `python run_untreated.py` followed by `python run_untreated_random.py` in the project environment to reproduce the comparison. [All random refits](draws.csv) · [Summary](summary.csv) · [Seeds and inputs](manifest.json) · [All three splits and ranked removals](../report.md)
