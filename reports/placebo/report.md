# Did the groups already differ before job training?

The future trainees and randomized controls had nearly identical average pre-training earnings. Their difference was **−$11** (95% interval −$998 to $975). The same trainees had much lower earnings than the survey controls. After adjusting for the two historical race and ethnicity indicators, boosted trees estimated gaps of **−$9,677 with CPS** and **−$13,300 with PSID**.

Training occurred later, so its causal effect on these earnings is zero. A negative gap means the future trainees were already earning less than the people used to represent them. The estimates are in 1982 US dollars. [Original study and sample construction](https://users.nber.org/~rdehejia/papers/dehejia_wahba_jasa.pdf) · [Data units](https://vincentarelbundock.github.io/Rdatasets/doc/camerondata/nswproject.html)

## Estimates on the primary split

| Comparison | Model | Two indicators, gap (95% interval) | Six demographics, gap (95% interval) |
|---|---|---:|---:|
| Experiment | Randomized difference in means | −$11 (−$998 to $975) | Same experimental comparison |
| CPS | Regularized regression | −$9,677 (−$10,516 to −$8,838) | −$4,839 (−$5,729 to −$3,949) |
| CPS | Boosted trees | −$9,677 (−$10,517 to −$8,837) | −$6,500 (−$7,664 to −$5,336) |
| PSID | Regularized regression | −$13,300 (−$14,304 to −$12,296) | −$7,280 (−$8,803 to −$5,758) |
| PSID | Boosted trees | −$13,300 (−$14,307 to −$12,294) | −$7,963 (−$9,282 to −$6,643) |

![Pre-training earnings gaps with individual 95% intervals](placebo.svg)

Before adjustment, the trainees averaged $2,096. The randomized controls averaged $2,107, CPS controls $14,017, and PSID controls $19,429. The same 185 trainees appear in every comparison. [Sample means and counts](raw_means.csv)

## What we allowed the models to see

The primary specification uses the historical Black and Hispanic indicators as proxies for characteristics that predate training. For each survey we fit the same five-fold doubly robust estimators as in the 1978 analysis. We use 1974 earnings only as the outcome. We exclude every earnings variable from the predictors, including 1975 and 1978 earnings. The randomized comparison is the unadjusted difference in means.

As a sensitivity check, we add age, education, marital status, and high-school completion status as recorded in the source files. Their timing relative to the placebo earnings period is uncertain. With these six demographics, the boosted-tree gaps shrink to −$6,500 with CPS and −$7,963 with PSID. The future trainees still earned substantially less in both comparisons.

## How much of the difference could be chance?

The intervals in the table apply to each earnings gap individually. We also paired the estimates on the shared trainees and calculated simultaneous 95% intervals across six comparisons between groups. In the two-indicator analysis, all four survey-versus-experiment intervals fall entirely below zero. We ran the analysis on 3 fold splits to check sensitivity to how the data were divided. [Paired comparisons and adjusted p-values](contrasts.csv) · [Estimates for every split](estimates.csv)

Intervals use an independent-person sampling approximation within each source. The released files lack the information needed to account for the original survey designs. The exercise was exploratory and followed our earlier analyses of these samples.

## What this tells us about the 1978 result

Demographic adjustment alone leaves a substantial pre-training earnings gap. One reason is how the groups were selected. The experimental subset includes later entrants with a history of unemployment. There is also a measurement difference. The NSW field labeled 1974 earnings covers months 13–24 before each person’s assignment, while survey earnings refer to the calendar year. Both comparisons look backward, but their dates do not align for everyone. [Smith and Todd, study of the original records](https://doi.org/10.1016/j.jeconom.2004.04.011)

The 1978 models also used two years of prior earnings. How much bias remains after that extra adjustment is still open. Subtracting these placebo gaps from the estimated 1978 gain would assume the same bias across different outcomes and different models. [1978 earnings estimates](../psid/report.md) · [Paired tests for the 1978 estimates](../gaps/report.md)

## Reproduce

From the repository root, activate the project environment and run `python run_placebo.py` to recreate the tables, figure, and report. [Sources, settings, and checksums](manifest.json)
