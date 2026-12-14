"""Cross-fitted, unnormalized doubly robust ATT score (not a PLR coefficient)."""
import numpy as np
from scipy.stats import norm
from sklearn.base import clone
from sklearn.model_selection import PredefinedSplit, StratifiedKFold


def _vectors(y, d, m0, e):
    arrays = [np.asarray(v, dtype=float) for v in (y, d, m0, e)]
    if any(v.ndim != 1 for v in arrays) or len({len(v) for v in arrays}) != 1:
        raise ValueError('Inputs must be equal-length one-dimensional arrays')
    if not all(np.isfinite(v).all() for v in arrays):
        raise ValueError('Inputs must be finite')
    y, d, m0, e = arrays
    if not np.isin(d, [0, 1]).all() or min(np.sum(d == 0), np.sum(d == 1)) < 2:
        raise ValueError('Need binary treatment and at least two people per arm')
    if np.any((e <= 0) | (e >= 1)):
        raise ValueError('Propensities must be strictly between zero and one; no silent clipping')
    return y, d, m0, e


def att_score(y, d, m0, e):
    """Return ATT and an asymptotic influence-function interval.

    phi = [D*(Y-m0-theta) - (1-D)*e/(1-e)*(Y-m0)] / mean(D).
    Uses the empirical second moment of phi / n (the DML convention).
    Inference assumes an iid mixture, overlap and adequate nuisance convergence.
    No guarantee under nuisance misspecification, weak overlap or small samples.
    """
    y, d, m0, e = _vectors(y, d, m0, e)
    p = d.mean()
    weights = (1-d)*e/(1-e)
    uncentered = (d*(y-m0) - weights*(y-m0))/p
    theta = uncentered.mean()
    influence = uncentered - d*theta/p
    se = np.sqrt(np.mean(influence**2)/len(y))
    z = norm.ppf(.975)
    result = {'estimate': float(theta), 'standard_error': float(se),
              'ci95_low': float(theta-z*se), 'ci95_high': float(theta+z*se)}
    return result, influence


def crossfit(x, y, d, outcome_model, propensity_model, n_splits=5, seed=20261214, *, fold_ids=None):
    """Fit m0 on training controls and e on all training rows; predict held-out rows.

    Pass preprocessing as part of each sklearn pipeline so it is fit inside folds.
    Hyperparameters are fixed by the caller; no tuning on held-out outcomes.
    Pass original fold IDs for retained rows to preserve assignment in deletion refits.
    """
    x, y, d = np.asarray(x, dtype=float), np.asarray(y, dtype=float), np.asarray(d, dtype=float)
    if x.ndim != 2 or y.ndim != 1 or d.ndim != 1 or not (len(x) == len(y) == len(d)):
        raise ValueError('Invalid feature/outcome/treatment shapes')
    if not all(np.isfinite(a).all() for a in (x, y, d)) or not np.isin(d, [0, 1]).all():
        raise ValueError('Features and outcomes must be finite and treatment binary')
    if n_splits < 2 or min(np.sum(d == 0), np.sum(d == 1)) < n_splits:
        raise ValueError('Each arm must contain at least n_splits observations')
    m0, e = np.full(len(y), np.nan), np.full(len(y), np.nan)
    folds, visits = np.full(len(y), -1), np.zeros(len(y), dtype=int)
    audit = []
    if fold_ids is None:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    else:
        fold_ids = np.asarray(fold_ids)
        if (fold_ids.shape != y.shape or not np.issubdtype(fold_ids.dtype, np.integer)
                or not np.array_equal(np.unique(fold_ids), np.arange(n_splits))):
            raise ValueError('Fold IDs must assign every row to one of the specified folds')
        splitter = PredefinedSplit(fold_ids)
    for k, (train, test) in enumerate(splitter.split(x, d)):
        if np.intersect1d(train, test).size:
            raise RuntimeError('Training and held-out rows overlap')
        controls = train[d[train] == 0]
        reg, clf = clone(outcome_model), clone(propensity_model)
        reg.fit(x[controls], y[controls])
        clf.fit(x[train], d[train])
        m0[test] = reg.predict(x[test])
        positive = list(clf.classes_).index(1)
        e[test] = clf.predict_proba(x[test])[:, positive]
        folds[test], visits[test] = k, visits[test]+1
        audit.append({'fold': k, 'train_n': len(train), 'test_n': len(test),
                      'outcome_train_controls': len(controls),
                      'test_treated': int(d[test].sum()), 'train_test_overlap': 0})
    if not (visits == 1).all():
        raise RuntimeError('Every row must receive exactly one held-out prediction')
    _vectors(y, d, m0, e)
    return m0, e, folds, audit


def weight_diagnostics(d, e):
    d, e = np.asarray(d), np.asarray(e)
    w = e[d == 0]/(1-e[d == 0])
    result = {'control_effective_sample_size': float(w.sum()**2/np.sum(w**2)),
              'control_weight_sum_over_treated_n': float(w.sum()/d.sum()),
              'max_control_odds_weight': float(w.max()),
              'largest_normalized_control_weight': float(w.max()/w.sum()),
              'top_10_control_weight_share': float(np.sort(w)[-10:].sum()/w.sum()),
              'treated_above_max_control_propensity': float(np.mean(e[d == 1] > e[d == 0].max()))}
    for arm in (0, 1):
        for q, label in [(0, 'min'), (.5, 'median'), (.95, 'p95'), (1, 'max')]:
            result[f'propensity_arm_{arm}_{label}'] = float(np.quantile(e[d == arm], q))
    return result
