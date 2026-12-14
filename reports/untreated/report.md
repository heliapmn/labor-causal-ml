# How well do CPS and PSID reproduce untreated earnings?

Dropping the ten highest-weight survey controls reversed the sign of the earnings gap in **6 of 6 PSID fits** and **0 of 6 CPS fits**. With everyone included, the primary boosted-tree gap was −$464 with CPS and $180 with PSID. All 12 individual 95% intervals across models, surveys and splits include zero. The primary intervals allow discrepancies exceeding $1,000.

We compare the same 260 NSW controls with untreated CPS and PSID survey groups. None of the 185 NSW trainees enter this analysis. A positive gap means the NSW controls earned more in 1978 than the survey-based estimate for people with their characteristics. The dollar units are 1982 US dollars. [Original 1978 results for trainees](../psid/report.md) · [Smith and Todd on comparisons among untreated groups](https://doi.org/10.1016/j.jeconom.2004.04.011)

## How much does the split matter?

| Survey | Model | Primary split | Split 2 | Split 3 | Primary 95% interval |
|---|---|---:|---:|---:|---:|
| CPS | Regularized regression | −$503 | −$509 | −$496 | −$1,391 to $384 |
| CPS | Boosted trees | −$464 | −$123 | −$52 | −$1,861 to $933 |
| PSID | Regularized regression | $497 | $405 | $417 | −$1,147 to $2,140 |
| PSID | Boosted trees | $180 | $699 | $136 | −$1,252 to $1,612 |

The unadjusted average was $4,555 for the NSW controls, $14,847 for the 15,992 CPS controls and $21,554 for the 2,490 PSID controls. Each split reassigns the same people to five training and prediction folds. These are three views of the same observations. [Raw averages](raw_means.csv) · [Estimates and intervals for every split](estimates.csv)

## Do a few survey controls drive the estimates?

With **CPS**, the primary boosted-tree estimate moved from −$464 to −$317. Across the three splits, removing ten controls changed it by −$344 to $147.

With **PSID**, the primary boosted-tree estimate moved from $180 to −$1,366. Across the three splits, removing ten controls changed it by −$2,610 to −$394.

![Adjusted earnings gaps as high-weight survey controls are removed, for each survey, model, and split](influence.svg)

The table shows weight concentration on the primary split and the **change from the full-sample estimate** after each removal. A positive change moves the estimated gap upward.

| Survey | Model | Effective control count | Weight on top 10 | Remove 1 | Remove 5 | Remove 10 |
|---|---|---:|---:|---:|---:|---:|
| CPS | Regularized regression | 339.6 | 6.3% | $14 | $0 | $93 |
| CPS | Boosted trees | 73.4 | 30.5% | $326 | $229 | $147 |
| PSID | Regularized regression | 39.6 | 43.6% | −$358 | −$927 | −$1,510 |
| PSID | Boosted trees | 19.2 | 61.4% | $84 | −$846 | −$1,546 |

The model gives a survey control more weight when their recorded characteristics resemble those of the NSW controls. These weights come from predicted odds of belonging to the NSW group. Survey sampling weights serve a different purpose. The effective control count equals the actual survey count when weights are equal and falls as weight concentrates. The contribution of a high-weight person also depends on how far their earnings fell from the model prediction.

For each model, survey and split, we rank controls once by their original held-out odds, then remove the top 1, 5 or 10. Each time we keep all 260 NSW controls and refit both the earnings model and the group-membership model. Every remaining person stays in their original fold. Each point in the chart is a separate fit. For boosted trees with PSID on the primary split, holding the original predictions fixed while deleting ten records changes the gap by −$1,090. Refitting on the remaining people gives a total change of −$1,546. The deleted records themselves account for much of the movement. [All deletion results](deletions.csv)

The published rankings break equal odds by original survey row order. Two CPS controls tied for tenth place in the primary boosted-tree fit. Choosing either gives refitted gaps ranging from −$317 to −$98. This choice affects the size of the CPS shift. [Refits for all cutoff ties](cutoff_ties.csv)

For boosted trees, 8 CPS controls and 7 PSID controls appeared in their survey’s top ten on all three splits. The three top-ten lists contained 11 distinct CPS controls and 13 distinct PSID controls in total. [Top-ten recurrence by survey and model](top_ten_recurrence.csv)

We also compared each primary-split top-ten deletion with refits that drop ten randomly chosen survey controls. This shows how unusual the change is relative to removing the same number of ordinary survey records. [Random deletion comparison](random/report.md)

## What this tells us about the training estimate

Both groups went without NSW training. A remaining earnings gap can therefore reflect differences in who was sampled, how earnings were measured, or how the model adjusted for observed characteristics. Even a small gap can come with substantial uncertainty. These 260 controls and the 185 trainees are different realized samples. This exercise cannot give the exact bias in the original $1,797 estimate.

We used the original eight predictors, including both years of prior earnings, the published learner settings and the same three seeds. Full-sample intervals use influence contributions centered separately within NSW and within each survey, with their sample sizes held fixed. They are approximate individual intervals and assume independent observations within each source. Shared NSW controls and reused survey records correlate the estimates. Weak overlap and unavailable survey-design information limit precision. The deletion paths measure sensitivity to the chosen records. [Estimation method](../../docs/causal-ml-method.md) · [1974 placebo](../placebo/report.md)

## Reproduce

Run `python run_untreated.py` from the repository root with the project environment active. The split seeds in table order are 20261214, 20261215, 20261216. [Settings, data sources and software versions](manifest.json)
