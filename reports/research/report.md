# Estimating the earnings return to job training

**Experimental evidence, survey comparisons, and hidden bias in the National Supported Work study**<br/>
Research report · 15 December 2026 · [Project repository](https://github.com/heliapmn/labor-causal-ml) · [PDF edition](report.pdf)

## Abstract

How much weight should an economist put on a machine-learning estimate of a **$1,797 gain in annual earnings**? In a historical US job-training experiment, the 185 men in the training group earned an average of $1,794 more in 1978 than the 260 randomized controls. Replacing the controls with Current Population Survey respondents and adjusting for demographics and earnings history gives $1,797. Both estimates favor training. Yet their paired difference has a simultaneous 95% interval from −$1,555 to +$1,559. The experiment gives the strongest evidence of a positive average gain for this group. The survey analysis makes a gain around $1,800 plausible, while leaving its exact size sensitive to the comparison workers and to unmeasured differences.

## Research design

The question is what the trainees would have earned in 1978 without training. We use the Dehejia–Wahba male subset of the National Supported Work (NSW) experiment with two years of pre-training earnings information. The training and randomized control groups averaged $6,349 and $4,555 in 1978. Random assignment supports a comparison by assignment in this subset. Interpreting it as the effect of receiving training also assumes people received their assigned treatment and follow-up preserved comparability. All dollar amounts are annual real earnings in **1982 US dollars**. [Experimental sample and means](../benchmark.md) · [Sample definition](https://users.nber.org/~rdehejia/nswdata2.html) · [Dollar units](https://vincentarelbundock.github.io/Rdatasets/doc/camerondata/nswproject.html)

For the observational estimate, we keep the 185 trainees and replace the randomized controls with either 15,992 Current Population Survey (CPS1) controls or 2,490 Panel Study of Income Dynamics (PSID1) controls. Before adjustment, trainees’ 1978 earnings were $8,498 lower than CPS controls’ and $15,205 lower than PSID controls’. The target is the **average treatment effect on the treated** (ATT) among the historical trainees represented by these 185 men. [Comparison samples and raw estimates](../psid/comparison.csv)

## Earnings estimates

| Comparison group | Method | Estimated gain | Approximate 95% interval |
|---|---|---:|---:|
| Randomized NSW controls | Difference in means | +$1,794 | $479 to $3,109 |
| CPS controls | Regularized regression | +$1,277 | $9 to $2,544 |
| CPS controls | Boosted trees | **+$1,797** | **$283 to $3,310** |
| PSID controls | Regularized regression | +$2,209 | $404 to $4,014 |
| PSID controls | Boosted trees | +$2,192 | −$341 to $4,725 |

Each interval describes one estimate on the primary split. For example, the CPS boosted-tree result is compatible with gains of several hundred or several thousand dollars under the model assumptions. The interval quantifies sampling uncertainty conditional on those assumptions. [Estimates and standard errors](../psid/comparison.csv)

<!-- pagebreak -->

## What the apparent agreement tells us

![Five estimates of 1978 earnings gains and six paired differences. All six simultaneous intervals for the differences include zero.](earnings-comparisons.svg)

**Figure 1.** The upper panel gives individual 95% intervals for the gains. The lower panel gives simultaneous 95% intervals for the six differences between gains. Positive differences favor the first named source. [Level estimates](../psid/comparison.csv) · [Paired comparisons](../gaps/contrasts.csv)

All five estimates reuse the same 185 trainees. Their observed average earnings cancel when two estimates are subtracted. The difference comes from how each comparison reconstructs earnings without training. Using unrounded estimates, boosted CPS exceeds the experiment by just **$2.29**. Even a $1,000 discrepancy in either direction fits inside its simultaneous interval.

The joint test gave **p = 0.564**. If all six underlying gaps were zero, the test's sampling model would produce a largest standardized gap at least this large about 56% of the time. The data therefore leave equality and economically important differences plausible. The joint test was specified after seeing the estimates. We also refit all models in 399 resamples. Within each resample, all five estimates used a common draw of trainees. The middle 95% of the resulting CPS boosted-tree gaps against the experiment ran from −$1,609 to +$1,496. These resampling ranges describe one comparison at a time. [Joint test](../gaps/report.md) · [Full-model refits](../gaps/refits/report.md)

<!-- pagebreak -->

## Can the surveys reconstruct earnings without training?

**How the adjustment works.** One model predicts untreated earnings from age, schooling, the historical Black and Hispanic indicators, marital status, degree status, and earnings in 1974 and 1975. A second model predicts whether a person in the combined sample comes from the trainee group or the survey. Survey workers with a profile common among trainees get more weight. Their actual earnings reveal errors in the first model’s predictions, giving a correction to the trainees’ predicted earnings without training. We estimate the gain by comparing that corrected prediction with what the trainees earned. [Estimator and assumptions](../../docs/causal-ml-method.md)

Each person receives predictions from models trained on the other four of five folds. We use two prespecified model pairs and three splits. This method is called **cross-fitted, doubly robust estimation**. The adjusted estimate can remain consistent if either the untreated earnings model or the group-membership model is consistently estimated. Both routes require comparable untreated earnings given the recorded characteristics and survey controls with profiles like the trainees’. Cross-fitting cannot supply information about workers missing from the survey. The boosted CPS estimate ranged from $1,552 to $1,797 across splits. [Settings](../../configs/causal_ml.json) · [CPS results](../causal_ml/report.md)

**A check before training.** Future trainees earned only $11 less than randomized controls in the pre-training earnings measure. With the two historical race and ethnicity indicators as predictors, boosted trees still found large shortfalls against CPS (−$9,677) and PSID (−$13,300). Adding four more demographics left gaps of −$6,500 and −$7,963. Earnings histories were withheld to avoid predicting a past outcome with itself or later earnings. NSW measured months 13–24 before each person’s assignment, whereas the surveys used calendar 1974. Both selection and different time windows can contribute to the gaps. Subtracting these figures from the 1978 estimate would misstate the bias. [Pre-training comparison](../placebo/report.md)

**A check in the outcome year.** We also used the surveys to predict what the 260 *untreated* NSW controls earned in 1978. This time the models could use both prior earnings years. A successful reconstruction should give a gap near zero. The primary boosted CPS gap was −$464 (95% interval −$1,861 to +$933), and the PSID gap was +$180 (−$1,252 to +$1,612). All 12 intervals across surveys, models, and splits included zero. The CPS model can reproduce the untreated group’s mean within a wide margin. This check by itself tells us little about the direction of the training effect. Applying this check to trainees assumes the approach works as well for them as for NSW controls. [All three untreated splits](../untreated/report.md)

**Who carries the comparison?** Ten survey workers carried 25% of the control weight for the boosted CPS trainee estimate and 66% for PSID. The corresponding effective control counts were 90.5 and 17.6. Removing those ten and refitting moved CPS from $1,797 to $1,446 and PSID from $2,192 to $669. These trainee refits also reassigned the remaining people to folds. In the separate untreated check, with folds held fixed, the same ranking rule reversed the gap’s sign for PSID in six of six fits and for CPS in zero of six. In the primary boosted fits, ranked deletions moved the untreated gap by $147 for CPS and $1,546 for PSID in absolute value. Removing ten workers at random moved it by a median of $24 and $81 across 99 draws per survey. CPS has the better-supported comparison of the two, although a few workers still matter. [Trainee influence](../reliability/report.md) · [PSID weights](../psid/report.md) · [Random deletions](../untreated/random/report.md)

<!-- pagebreak -->

## How strong would a hidden difference have to be?

Imagine that trainees lived in places with better access to employers than otherwise similar CPS workers. If that advantage raised earnings even without training, the CPS estimate could credit training for some of the gain. How much could such a factor change the result? We use the two observed years of past earnings as a yardstick. Removing both from the model moves the estimate from **+$1,797 to −$3,682**. Restoring them explains 41.7% of the residual variation in untreated CPS earnings in the reduced model and accounts for 73.1% on the scale measuring changes in comparison weights. These are two separate strengths. [Earnings benchmark](../hidden_bias/benchmarks.csv)

| Assumed alignment of the hidden factor | Strength allowing a zero point estimate | Strength allowing zero into the 95% interval |
|---|---:|---:|
| Most adverse possible alignment | **4.2%** of each benchmark strength | 0.65% of each |
| Alignment magnitude observed for past earnings, in the adverse direction | **36.7%** of each benchmark strength | 6.5% of each |

**How to read 4.2%.** Alignment asks whether the people whose predicted untreated earnings would rise most are also the people whose weights would change most, in the direction that exaggerates the gain. If the two changes line up perfectly, about 1.7% of remaining CPS earnings variation and 3.0% on the weighting scale would suffice to allow a zero gain. Those are 4.2% of the two earnings-history benchmarks, using the unrounded threshold. A smaller hidden difference could already bring zero inside the interval because the original estimate has sampling uncertainty.

**How to read 36.7%.** Past earnings showed much weaker alignment, about 0.10 in magnitude. If the hypothetical local-job advantage had that same alignment magnitude, it would need about 37% of each benchmark strength to allow a zero gain, roughly 15% on the earnings scale and 27% on the weighting scale. This scenario reverses the direction seen when we removed observed earnings. To explain away the gain, the hidden factor must have made the estimate too high. Removing the observed earnings variables made it lower.

These percentages give conditions under which zero is compatible with the estimate. The study cannot assign a probability to the existence of the hypothetical factor. The intervals hold the chosen strengths and alignment fixed. Calibration adds uncertainty of its own, especially because relatively few CPS controls carry substantial weight. [Sensitivity report and assumptions](../hidden_bias/report.md) · [Omitted-variable bias framework](https://www.nber.org/papers/w30302)

### What happens when the true gain is known?

We generated 100 datasets of 1,000 people in each of four designs, with a true gain of two synthetic earnings units. Boosted-tree 95% intervals included the true gain in 96 of 100 linear-design runs, 30 of 100 nonlinear runs, one of 100 weak-overlap runs, and zero of 100 hidden-confounding runs. All 800 fits across both learners completed. These examples show how narrow intervals can miss the truth when workers with comparable profiles are scarce or an important factor is hidden. The simulations use their own populations, so the frequencies cannot tell us the coverage probability for the historical CPS study. [Simulation designs](../../docs/reliability-design.md) · [Simulation results](../reliability/simulation_summary.csv)

<!-- pagebreak -->

## How much weight should we put on $1,797?

**A positive average gain for this group is credible.** The strongest reason is the randomized comparison, which places the estimated gain at $1,794 and its approximate 95% interval at $479–$3,109. The positive adjusted CPS estimates across both models and all three splits are consistent with that finding. The untreated comparison adds some reassurance that the full CPS model can reconstruct earnings for people who qualified for the experiment.

**About $1,800 is a reasonable working estimate.** Its apparent accuracy to within a few dollars deserves little weight. The shared trainees, the roughly ±$1,550 paired uncertainty, the shift to $1,277 under regularized regression, and the influence of a small number of controls all limit precision. The hidden-bias analysis also shows how an unmeasured advantage could account for the gain. The PSID results reinforce the practical importance of finding comparable workers. For an economic calculation that depends on the exact dollar return, the experimental interval conveys the evidence more faithfully than a single rounded figure.

**Scope matters for policy.** These results concern average annual earnings in 1978 for a selected group of male NSW participants. A one-year earnings gain alone cannot establish lifetime returns, individual benefits, or whether the program covered its costs. Applying the estimate to a different training program, labor market, or decade would require evidence about that setting. The released records also lack survey clustering and design information for design-based inference. The reported observational intervals approximate independent sampling and depend on sufficiently accurate prediction and adequate overlap. [Research protocol](../../docs/research-protocol.md)

## Data, code, and replication

The repository checks the downloaded source files against recorded hashes and keeps raw individual records outside version control. The experimental input is a documented mirror. Row-by-row equivalence to the original NSW archive remains unverified. The learner settings and primary split were fixed before the main observational runs. The later gap tests, falsification exercises, and hidden-bias checks were exploratory. [Experimental data audit](../benchmark.md) · [Analysis settings](../../configs/causal_ml.json) · [PSID provenance](../psid/manifest.json)

The repository README gives the Python environment and commands for each stage, including the 399 joint refits. The figure can be regenerated from the published CSV tables with `python reports/research/make_figure.py`. [Reproduction instructions](../../README.md) · [Figure source](make_figure.py) · [PDF build script](build_pdf.py)

## Selected literature

- LaLonde (1986) compares observational earnings estimates with the experimental NSW result. [American Economic Review](https://www.jstor.org/stable/1806062)
- Dehejia and Wahba (1999) revisit the NSW experimental benchmark using nonexperimental comparison groups and propensity scores. [Journal article](https://doi.org/10.1080/01621459.1999.10473858)
- Smith and Todd (2005) examine how comparison-group choice, data quality, and estimator specification affect this exercise. [Journal article](https://doi.org/10.1016/j.jeconom.2004.04.011)
- Chernozhukov and colleagues (2018) develop cross-fitting and orthogonal scores for treatment-effect estimation. [Journal article](https://doi.org/10.1111/ectj.12097)
- Chernozhukov and colleagues (2022) derive bounds on omitted-variable bias from a hidden factor’s strength on the outcome and weighting scales. [Working paper](https://www.nber.org/papers/w30302)
