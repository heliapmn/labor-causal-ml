# First lesson: understand the benchmark

## The economic question

What would a participant have earned with training compared with what that same participant would have earned without it? We cannot observe both outcomes for the same person. A well-conducted randomized experiment provides a comparison group whose outcomes can estimate the missing counterfactual on average, subject to the design and follow-up assumptions.

## What we calculated

The training group's average 1978 earnings were $6,349.14; the control group's average was $4,554.80. Subtracting the second from the first gives $1,794.34. These are historical real-earnings units from the dataset, not present-day dollars.

In `benchmark.py`, `contrast()` implements this subtraction and its unpooled standard error:

    estimated effect = mean(treated earnings) - mean(control earnings)
    standard error = sqrt(variance(treated)/n_treated + variance(control)/n_control)

The approximate 95% confidence interval is the estimated effect plus or minus 1.96 standard errors. Its positive endpoints support a positive average difference under this approximation. They do not prove that everyone benefited. Confidence intervals describe the repeated-sampling behavior of an inference procedure; this interval is not a 95% probability statement about a fixed parameter.

## Why machine learning comes later

If people choose whether to participate, their motivation, prior earnings, or circumstances may also affect future earnings. Comparing raw averages then mixes the program effect with selection differences. ML can flexibly adjust for observed characteristics, but it does not automatically remove unobserved confounding.

We will later replace the experimental controls with observational controls and study whether adjustment recovers a comparable effect for the treated population. The experimental estimate itself has uncertainty, which must be carried into that comparison.

## Your first exercise

Read the short benchmark report, then answer in your own words:

1. Why is the earnings difference more credible in a randomized experiment than in a comparison of volunteers and nonvolunteers?
2. Does the $1,794 estimate mean every participant gained $1,794?
3. If an ML estimate differs from this benchmark, what explanations besides a bad ML algorithm should we consider?

Start with `contrast()` in the code. You do not need to understand the download and file-writing code yet.
