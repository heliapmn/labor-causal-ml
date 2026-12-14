# Sensitivity of the earnings gaps to refitting

We drew 399 new samples from the original records and recalculated all five estimates in each sample. 399 joint refits succeeded and 0 failed. The table gives the observed gaps and the middle 95% of resampled gaps in 1978 earnings, expressed in 1982 US dollars.

| Learner | Signed comparison | Observed gap ($) | Refit percentiles, 2.5% to 97.5% ($) |
|---|---|---:|---:|
| Ridge / logistic | CPS − experiment | -518 | -1,385 to +472 |
| Ridge / logistic | PSID − experiment | +415 | -1,231 to +2,320 |
| Ridge / logistic | PSID − CPS | +932 | -484 to +2,672 |
| Boosted trees | CPS − experiment | +2 | -1,609 to +1,496 |
| Boosted trees | PSID − experiment | +398 | -1,994 to +3,811 |
| Boosted trees | PSID − CPS | +396 | -2,483 to +4,104 |

6 of the six refit ranges include zero. Use the simultaneous gap tests for the formal comparison across sources.

## How the check works

Each draw resamples the 185 NSW trainees once and uses those same people in every estimate. The 260 randomized controls, 15,992 CPS controls and 2,490 PSID controls are each redrawn independently. Sampling is with replacement, so a sampled person can appear several times. Trainees and survey controls stay inside their original cross-fitting folds. All copies of each record stay together. The NSW experimental controls enter only the difference in group means. Each observational model learns its preprocessing, earnings predictions and treatment probabilities afresh using the original specifications.

A positive gap means the first source gives the larger earnings estimate. The ranges describe sensitivity to drawing different people and refitting each model on the primary split. Each range describes one comparison. Tail percentiles can move with the Monte Carlo seed. Source counts and fold counts are held fixed. This exercise assumes independent rows within source and independent control sources. Household and survey sampling designs, possible unmeasured differences and missing comparability are outside its scope.

## Reproduction

Run `python run_gap_refits.py` from the repository root. The default 399 replicates were chosen using runtime measurements before inspecting bootstrap effects. The bootstrap seed is 438719. All learners use the original primary split and model seed 20261214. The unresampled analysis must match each published estimate within $0.00001 before refitting begins.

The machine-readable files contain the numeric ranges, all replicate-level estimates and gaps, and the original-estimate comparison with source and configuration information. [Summary](summary.csv) · [Refit draws](draws.csv) · [Run manifest](manifest.json) · [Joint gap tests](../report.md)
