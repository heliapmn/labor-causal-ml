"""Use 1974 earnings as a pre-training placebo outcome for the NSW, CPS and PSID comparisons."""
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
import warnings

import pandas as pd
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from labor_causal_ml.data import load_source
from labor_causal_ml.estimators import crossfit
from labor_causal_ml.gap_inference import gap_inference
from labor_causal_ml.psid_data import load_psid
from run_causal_ml import models
from run_gap_inference import ALPHA, MULTIPLIER_DRAWS, MULTIPLIER_SEED, load_model_config


ROOT = Path(__file__).resolve().parent
OUTCOME = 're74'
PRIMARY_SPECIFICATION = 'stable_indicators'
SPECIFICATIONS = {
    PRIMARY_SPECIFICATION: ('black', 'hisp'),
    'all_demographics': ('age', 'educ', 'black', 'hisp', 'marr', 'nodegree'),
}


def assemble_samples():
    nsw, nsw_meta = load_source('nsw_mixtape')
    cps, cps_meta = load_source('cps_mixtape')
    psid, psid_meta = load_psid()
    trainees = nsw.loc[nsw.treat == 1]
    experimental_controls = nsw.loc[nsw.treat == 0]
    controls = {'NSW': experimental_controls, 'CPS1': cps, 'PSID1': psid}
    treated_mean = trainees[OUTCOME].mean()
    raw_means = pd.DataFrame([
        {'sample': name, 'n_treated': len(trainees), 'n_controls': len(frame),
         'treated_mean': treated_mean, 'control_mean': frame[OUTCOME].mean(),
         'unadjusted_gap': treated_mean - frame[OUTCOME].mean()}
        for name, frame in controls.items()
    ])
    # Each pooled frame starts with the same trainee records in their original order.
    samples = {name: pd.concat([trainees, controls[name]], ignore_index=True)
               for name in ('CPS1', 'PSID1')}
    return (trainees[OUTCOME].to_numpy(), experimental_controls[OUTCOME].to_numpy(),
            samples, raw_means, [nsw_meta, cps_meta, psid_meta])


def fit_predictions(samples, features, config, seed):
    if tuple(features) not in SPECIFICATIONS.values():
        raise ValueError('Placebo predictors must match one of the two earnings-free specifications.')
    predictions = {}
    for sample, frame in samples.items():
        x = frame.loc[:, list(features)].to_numpy()
        y = frame[OUTCOME].to_numpy()
        d = frame.treat.to_numpy()
        for learner in config['learners']:
            regressor, classifier = models(learner, config, seed)
            m0, e, _, _ = crossfit(x, y, d, regressor, classifier, config['n_splits'], seed)
            predictions[sample, learner] = {'y': y, 'd': d, 'm0': m0, 'e': e}
    return predictions


def run():
    config = load_model_config()
    treated, experimental, samples, raw_means, sources = assemble_samples()
    tables = {'estimates': [], 'contrasts': []}
    inference = {}
    z = norm.isf(ALPHA / 2)
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter('error', ConvergenceWarning)
        for specification, features in SPECIFICATIONS.items():
            inference[specification] = {}
            for seed in config['seeds']:
                print(f'Fitting the 1974 placebo for {specification}, split {seed}', flush=True)
                predictions = fit_predictions(samples, features, config, seed)
                result = gap_inference(treated, experimental, predictions, draws=MULTIPLIER_DRAWS,
                                       seed=MULTIPLIER_SEED, alpha=ALPHA)
                levels = result['estimates']
                levels['ci95_low'] = levels.estimate - z * levels.standard_error
                levels['ci95_high'] = levels.estimate + z * levels.standard_error
                levels['p_value'] = 2 * norm.sf(abs(levels.estimate / levels.standard_error))
                for name, collected in tables.items():
                    table = result[name]
                    table.insert(0, 'is_primary', seed == config['primary_seed'])
                    table.insert(0, 'split_seed', seed)
                    table.insert(0, 'specification', specification)
                    collected.append(table)
                inference[specification][str(seed)] = {
                    **result['metadata'],
                    'global_max_test_p_value': float(result['contrasts'].p_value_fwer.min()),
                }
    outputs = {name: pd.concat(collected, ignore_index=True) for name, collected in tables.items()}
    outputs['raw_means'] = raw_means
    inputs = ('run_placebo.py', 'run_gap_inference.py', 'run_causal_ml.py', 'configs/causal_ml.json',
              'labor_causal_ml/data.py', 'labor_causal_ml/psid_data.py', 'labor_causal_ml/estimators.py',
              'labor_causal_ml/gap_inference.py', 'labor_causal_ml/placebo_report.py')
    manifest = {
        'run_at_utc': datetime.now(timezone.utc).isoformat(),
        'outcome': OUTCOME, 'units': 'Annual earnings in 1982 US dollars',
        'earnings_window': 'The historical NSW re74 field represents months 13–24 before assignment. '
                          'The CPS and PSID comparison fields represent calendar-year 1974 earnings.',
        'target': 'Pre-training earnings difference between future NSW trainees and a comparison group.',
        'primary_specification': PRIMARY_SPECIFICATION, 'features_by_specification': SPECIFICATIONS,
        'design': 'Exploratory negative-control outcome. The primary specification uses two historical '
                  'demographic indicators. The secondary analysis additionally uses age, education, marital '
                  'status and degree status as recorded at baseline. Their exact 1974 values are unverified. '
                  'No earnings are used as predictors. NSW controls enter only the experimental comparator.',
        'primary_seed': config['primary_seed'],
        'fit_settings': {k: v for k, v in config.items()
                         if k not in ('outcome', 'covariates', 'propensity_upper_caps', 'selection_policy')},
        'sources': sources,
        'counts': {'NSW_trainees': len(treated), **{row.sample + '_controls': row.n_controls
                                                   for row in raw_means.itertuples()}},
        'inference': 'All estimates use the same trainees. Standard errors condition on the sizes of four '
                     'independent source groups. Level intervals and p-values are pointwise normal '
                     'approximations against zero. Each specification and split has a separate family of '
                     'six paired source gaps with simultaneous 95% intervals and adjusted p-values. '
                     'Additional splits and the all-demographics specification are sensitivity checks. '
                     'Inference assumes independent people within source and omits survey clustering.',
        'inference_by_specification_and_split': inference,
        'python': platform.python_version(),
        'versions': {p: version(p) for p in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'threadpoolctl')},
        'input_sha256': {path: sha256((ROOT / path).read_bytes()).hexdigest() for path in inputs},
    }
    return outputs, manifest


def main():
    from labor_causal_ml.placebo_report import write_report

    tables, manifest = run()
    destination = ROOT / 'reports/placebo'
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.placebo-', dir=destination.parent) as temp:
        stage = Path(temp)
        for name, frame in tables.items():
            frame.to_csv(stage / f'{name}.csv', index=False)
        (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
        write_report(stage)
        for path in sorted(stage.iterdir()):
            path.replace(destination / path.name)


if __name__ == '__main__':
    main()
