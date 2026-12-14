# Labor Causal ML

**When can machine learning support credible job-training policy?**

A research project on experimental benchmarking, overlap, and the reliability of causal machine learning in labor economics.

## Status

First experimental benchmark completed on 14 December 2026. The 445-person Dehejia–Wahba sample yields a treatment-control mean earnings difference of $1,794.34, with an approximate 95% normal interval of [$479.21, $3,109.47] in the source's historical dollar units. This is an uncertain experimental benchmark, not a result from machine learning. The experimental benchmark and a first cross-fitted, doubly robust ATT analysis using CPS controls are available on GitHub. Read the [causal ML results](reports/causal_ml/report.md) and [method explanation](docs/causal-ml-method.md). An initial reliability study now tests four known-truth simulation scenarios and influential controls; read the [reliability report](reports/reliability/report.md). We repeated the same analysis with 2,490 PSID controls. Both models estimate a gain of about $2,200, with substantial sensitivity to the most heavily weighted controls. [PSID comparison and uncertainty](reports/psid/report.md).

Read [the benchmark report](reports/benchmark.md) and [the first lesson](docs/first-lesson.md).

## Run the first milestone

Python 3.8 or newer is sufficient; no third-party packages are needed for this milestone. From this repository's directory:

```bash
python3 benchmark.py
python3 -m unittest discover -s tests -p 'test_benchmark.py' -v
```

The first command downloads and validates the documented Rdatasets copy, caches it under `data/raw/`, and generates `reports/benchmark.md`, `reports/benchmark.json`, `reports/balance.csv`, and `reports/run-manifest.json`. Subsequent runs use the cache. To supply an already downloaded copy, use `python3 benchmark.py --data /path/to/nsw_mixtape.csv`. All input paths are checked against the expected SHA-256 checksum; changed bytes require explicit review.

The original NBER downloads were unavailable during setup. Provenance explicitly identifies the mirror; row-level equivalence to the original files has not been independently established. Raw data are excluded from Git. Five tests verify arithmetic, invariances, and invalid-input handling.

## Run the causal ML analysis

Use Python 3.9–3.12 (tested locally with Python 3.9.6). From the repository directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m unittest discover -s tests -v
python run_causal_ml.py
```

The analysis downloads a checksum-verified CPS comparison sample and generates the [report and figures](reports/causal_ml/report.md), machine-readable estimates, diagnostics, sensitivity results, a fold audit, and a run manifest. It uses five folds, two fixed learner pairs, and three prespecified seeds. The primary effect target is the ATT, not a constant treatment coefficient or DiD.

The tests include exact double-robustness examples, influence-function checks, detection of training-row leakage, invalid-input rejection, and recovery of a known simulated effect. These are implementation checks, not a full simulation study of statistical performance. Individual predictions and raw data stay local under `data/` and are excluded from Git.

To view this update in GitHub Desktop, choose **Fetch origin**, then **Pull origin** if offered. The report can be read directly on GitHub without running Python.

## Compare the CPS and PSID estimates

In the same Python environment, run `python run_psid.py` from the repository root. The command obtains the full PSID1 comparison sample, verifies its checksum and reruns the CPS specification with the same trainees. Open the [comparison report](reports/psid/report.md) for all three groups or the [primary estimates table](reports/psid/comparison.csv) for the numerical results.

### Can sampling variation explain the gaps?

The largest observed gap was $932. The regularized regression estimated a larger training gain with PSID controls than with CPS controls. Its simultaneous 95% interval runs from −$926 to +$2,790, so even the direction is uncertain. A joint test using the same 185 trainees across estimates found all six gaps compatible with sampling variation (p = 0.564). [Results and interval plot](reports/gaps/report.md)

Run `python run_gap_inference.py` to reproduce the paired tests and `python run_gap_refits.py` to see how much the gaps move when the people are resampled and the models retrained. [Full-refit results](reports/gaps/refits/report.md)

### Did the groups already differ before training?

Future trainees earned $11 less on average than randomized controls during the pre-training earnings period. After adjustment for two historical demographic indicators, boosted trees found that trainees already earned about $9,677 less than CPS controls and $13,300 less than PSID controls. Including four more demographics narrowed both gaps. The original 1978 model also used prior earnings, so this placebo cannot quantify the bias in its $1,797 estimate. Run `python run_placebo.py` to reproduce the analysis. [Placebo results, intervals and data timing](reports/placebo/report.md)

### Can the full model reproduce earnings for people who went without training?

We compared the 260 randomized NSW controls with both surveys in 1978, using both years of prior earnings. All 12 full-sample intervals included zero. Removing the ten highest-weighted PSID controls reversed the estimated gap for both models on every split. On the primary split, the boosted-tree estimate moved from +$180 to −$1,366 with PSID and from −$464 to −$317 with CPS. [Untreated comparison, all three splits and influence plot](reports/untreated/report.md)

On the primary split, deleting ten survey controls at random moved the boosted-tree estimate by a median of $24 for CPS and $81 for PSID across 99 draws per survey. Run `python run_untreated.py` for the ranked deletions and `python run_untreated_random.py` for the random deletions. [Random-deletion results](reports/untreated/random/report.md)

### Could hidden differences explain the $1,797 CPS estimate?

We benchmarked unmeasured differences against 1974 and 1975 earnings together. Under the most adverse alignment, a hidden factor with about **4.2% of each of the two measured strengths** of prior earnings would allow a zero training gain. With the alignment magnitude observed for prior earnings, acting in the opposite direction, that threshold rises to **36.7%**. The two strengths describe how much the factor could change predictions of untreated earnings and the weights used to compare trainees with CPS controls. Run `python run_hidden_bias.py` to reproduce the results. [Sensitivity thresholds, figure, and assumptions](reports/hidden_bias/report.md)

## Test reliability

With the same environment activated:

```bash
python run_reliability.py
```

This runs 100 simulated datasets per scenario (four scenarios, two learners, 800 fitted estimates) and refits the historical analysis after removing highly weighted controls. It also examines stronger weight caps. Read the [reliability report](reports/reliability/report.md) for bias, RMSE, confidence-interval coverage, failures, Monte Carlo precision, and limitations. The true simulated effect is 2 synthetic units, not dollars. These simulations are diagnostic and do not establish the causal validity of the historical application.

Use `python run_reliability.py --pilot` for a separate two-replication runtime check. The pilot is not published as research evidence. All simulation settings were fixed before this reliability run; empirical stress-test choices are explicitly exploratory because they respond to the previously observed weight concentration.

## Research question

How sensitive are cross-fitted, doubly robust estimates of job-training effects on earnings to the choice of observational comparison group and the degree of covariate overlap?

The initial application uses the National Supported Work (NSW) experiment and its historical CPS and PSID comparison samples. This is a replication and extension, not a claim of a new method. The distinctive proposed deliverable is a systematic reliability study joining empirical benchmarking with simulations in which causal truth is known.

## Planned deliverables

- A reproducible Python package with data validation and a command-line analysis pipeline.
- An experimental benchmark and explicitly aligned observational estimands.
- Conventional and machine-learning estimates with uncertainty and overlap diagnostics.
- A simulation study separating weak overlap, model misspecification, and unobserved confounding.
- A research report with methods, results, limitations, and a literature discussion.
- Clear figures and an accessible walkthrough that explains the economic and statistical choices.

See [the research protocol](docs/research-protocol.md) for the analysis specification and decision gates.

## Primary references

- [NSW and comparison data, Rajeev Dehejia](https://users.nber.org/~rdehejia/nswdata.html).
- [Chernozhukov et al., Double/Debiased Machine Learning for Treatment and Structural Parameters](https://www.nber.org/papers/w23564).
- [Athey, Tibshirani, and Wager, Generalized Random Forests](https://www.gsb.stanford.edu/faculty-research/publications/generalized-random-forests).

## Reproducibility policy

Record source URLs, retrieval dates, checksums, software versions, seeds, and analysis settings. Keep raw downloads separate from derived data. Publish download instructions rather than assuming permission to redistribute source data. Do not select specifications based on closeness to the experimental estimate.
