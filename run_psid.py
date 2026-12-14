"""Compare NSW trainees to the full PSID1 group under the published CPS specification."""
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from benchmark import contrast
from labor_causal_ml.data import FEATURES, load_source
from labor_causal_ml.estimators import att_score, crossfit, weight_diagnostics
from run_causal_ml import balance_table, models


ROOT = Path(__file__).resolve().parent


def perturb_controls(x, y, d, outcome, propensity, model_pair, config, reliability, seed):
    """Apply the same deletion/refit and fixed-prediction caps used in the CPS study."""
    controls = np.flatnonzero(d == 0)
    odds = propensity[controls] / (1 - propensity[controls])
    ranking = controls[np.argsort(-odds, kind='stable')]
    original, _ = att_score(y, d, outcome, propensity)
    rows = []
    for count in reliability['control_removals']:
        keep = np.ones(len(d), dtype=bool)
        keep[ranking[:count]] = False
        m, e, _, _ = crossfit(x[keep], y[keep], d[keep], *model_pair, config['n_splits'], seed)
        result, _ = att_score(y[keep], d[keep], m, e)
        rows.append({'check': 'remove_top_controls_and_refit', 'setting': count,
                     'controls_changed': count, 'estimate': result['estimate']})
    for cap in reliability['odds_caps']:
        e = propensity.copy()
        e[controls] = np.minimum(e[controls], cap / (1 + cap))
        result, _ = att_score(y, d, outcome, e)
        rows.append({'check': 'cap_control_odds_no_refit', 'setting': cap,
                     'controls_changed': int((odds > cap).sum()), 'estimate': result['estimate']})
    for row in rows:
        row['change_from_original'] = row['estimate'] - original['estimate']
    return rows


def analyze(treated, controls, config, reliability):
    """Fit each frozen CPS specification to the supplied comparison group."""
    if not ((treated.treat == 1).all() and (controls.treat == 0).all()):
        raise ValueError('Expected NSW trainees and a separate untreated comparison sample')
    if config['covariates'] != FEATURES or config['outcome'] != 're78':
        raise ValueError('Expected the eight baseline CPS covariates and 1978 earnings')
    frame = pd.concat([treated, controls], ignore_index=True)
    x, y, d = frame[FEATURES].to_numpy(), frame.re78.to_numpy(), frame.treat.to_numpy()
    primary = config['primary_seed']
    tables = {name: [] for name in ['estimates', 'diagnostics', 'balance', 'sensitivity', 'fold_audit']}
    raw = contrast(treated.re78.tolist(), controls.re78.tolist())
    tables['estimates'].append(dict(learner='none', method='Raw observational difference', seed=primary, **raw))
    for name in config['learners']:
        for seed in config['seeds']:
            pair = models(name, config, seed)
            m, e, _, audit = crossfit(x, y, d, *pair, config['n_splits'], seed)
            result, _ = att_score(y, d, m, e)
            tag = {'learner': name, 'seed': seed}
            tables['estimates'].append({**tag, 'method': 'DR ATT', **result,
                                        'interval_method': 'centered ATT influence function, asymptotic normal 95% interval'})
            control_odds = e[d == 0] / (1 - e[d == 0])
            outcome_att = np.mean(y[d == 1] - m[d == 1])
            ipw_att = y[d == 1].mean() - np.average(y[d == 0], weights=control_odds)
            for method, est in [('Outcome regression ATT', outcome_att), ('Normalized IPW ATT', ipw_att)]:
                tables['estimates'].append({**tag, 'method': method, 'estimate': est})
            tables['diagnostics'].append({**tag, **weight_diagnostics(d, e)})
            tables['fold_audit'].extend({**tag, **row} for row in audit)
            for cap in config['propensity_upper_caps']:
                capped, _ = att_score(y, d, m, np.minimum(e, cap))
                tables['sensitivity'].append({**tag, 'check': 'cap_propensity_no_refit', 'setting': cap,
                                              'controls_changed': int(np.sum((d == 0) & (e > cap))),
                                              'estimate': capped['estimate'],
                                              'change_from_original': capped['estimate'] - result['estimate']})
            if seed == primary:
                tables['balance'].extend({**tag, **row} for row in balance_table(frame, e, name))
                tables['sensitivity'].extend({**tag, **row} for row in
                                             perturb_controls(x, y, d, m, e, pair, config, reliability, seed))
    return {key: pd.DataFrame(rows) for key, rows in tables.items()}


def main():
    from labor_causal_ml.psid_data import load_psid
    from labor_causal_ml.psid_report import write_report

    config = json.loads((ROOT / 'configs/causal_ml.json').read_text())
    reliability = json.loads((ROOT / 'configs/reliability.json').read_text())
    cps_manifest_path = ROOT / 'reports/causal_ml/manifest.json'
    cps_manifest = json.loads(cps_manifest_path.read_text())
    if config != cps_manifest['config']:
        raise ValueError('The current model settings differ from the saved CPS analysis. Rerun run_causal_ml.py first.')
    nsw, nsw_meta = load_source('nsw_mixtape')
    treated = nsw[nsw.treat == 1]
    experimental_controls = nsw[nsw.treat == 0]
    controls, psid_meta = load_psid()
    if not (len(treated) == 185 and len(experimental_controls) == 260 and len(controls) == 2490):
        raise ValueError('This comparison requires the DW NSW sample and the full PSID1 sample')
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter('error', ConvergenceWarning)
        tables = analyze(treated, controls, config, reliability)

    benchmark = contrast(treated.re78.tolist(), experimental_controls.re78.tolist())
    primary = config['primary_seed']
    experiment = pd.DataFrame([{'sample': 'NSW', 'learner': 'none', 'method': 'Experimental benchmark', **benchmark}])
    cps_path = ROOT / 'reports/causal_ml/estimates.csv'
    cps = pd.read_csv(cps_path).assign(sample='CPS1')
    psid = tables['estimates'].assign(sample='PSID1')
    observational = pd.concat([cps, psid], ignore_index=True)
    selected = observational[(observational.seed == primary) & observational.method.isin(['Raw observational difference', 'DR ATT'])]
    columns = ['sample', 'learner', 'method', 'estimate', 'standard_error', 'ci95_low', 'ci95_high']
    tables['comparison'] = pd.concat([experiment, selected], ignore_index=True)[columns]
    sample_rows = []
    for label, group in [('NSW trainees', treated), ('NSW experimental controls', experimental_controls), ('PSID1 controls', controls)]:
        sample_rows.append({'group': label, 'count': len(group), 'mean_re74': group.re74.mean(),
                            'mean_re75': group.re75.mean(), 'mean_re78': group.re78.mean(),
                            'zero_re78_share': (group.re78 == 0).mean()})
    tables['sample'] = pd.DataFrame(sample_rows)

    out = ROOT / 'reports/psid'
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out / f'{name}.csv', index=False)
    inputs = ['benchmark.py', 'run_psid.py', 'run_causal_ml.py', 'labor_causal_ml/estimators.py',
              'labor_causal_ml/data.py', 'labor_causal_ml/psid_data.py', 'labor_causal_ml/psid_report.py',
              'configs/causal_ml.json',
              'configs/reliability.json', 'reports/causal_ml/estimates.csv', 'reports/causal_ml/manifest.json',
              'reports/causal_ml/diagnostics.csv']
    manifest = {'run_at_utc': datetime.now(timezone.utc).isoformat(), 'sources': [nsw_meta, psid_meta],
                'previous_cps_estimates': 'reports/causal_ml/estimates.csv', 'estimand': 'ATT for NSW trainees',
                'config': config, 'control_removals': reliability['control_removals'],
                'odds_caps': reliability['odds_caps'], 'python': platform.python_version(),
                'versions': {p: version(p) for p in ['numpy', 'pandas', 'scipy', 'scikit-learn', 'threadpoolctl']},
                'input_sha256': {p: sha256((ROOT / p).read_bytes()).hexdigest() for p in inputs}}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    write_report(out)
    print(tables['comparison'].to_string(index=False))


if __name__ == '__main__':
    main()
