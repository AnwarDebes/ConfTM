"""Bundled synthetic datasets used by the ConfTM experiments.

The "medical risk" dataset is a 10-feature, 4-class synthetic
classification task that mimics the structure of a clinical-decision-
support pipeline:

    Features:
        x0  -- high blood pressure
        x1  -- elevated heart rate
        x2  -- high glucose
        x3  -- abnormal ECG
        x4  -- recent chest pain
        x5  -- family history
        x6  -- age over 50
        x7  -- smoker
        x8  -- low oxygen saturation
        x9  -- elevated troponin

    Classes (risk level):
        0 -- Low (default)
        1 -- Moderate (any of {troponin, abnormal_ECG, chest_pain})
        2 -- High   (chest_pain AND troponin) OR (oxygen low AND age50+)
        3 -- Critical (chest_pain AND ECG AND troponin) OR (low_oxygen AND elevated_HR)

The label is a clean Boolean rule over the features.  Add Bernoulli
label noise via ``noise``.

Drift variant: ``make_with_drift`` produces a stream where halfway
through, the prevalence of a small subset of features shifts (simulating
seasonal trends or a regional cohort change).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Tuple

import numpy as np


@dataclass
class MedRiskColumns:
    high_bp: int = 0
    elevated_hr: int = 1
    high_glucose: int = 2
    abnormal_ecg: int = 3
    chest_pain: int = 4
    family_history: int = 5
    age_over_50: int = 6
    smoker: int = 7
    low_oxygen: int = 8
    elevated_troponin: int = 9
    n_features: int = 10


def med_risk_oracle(x: np.ndarray, cols: MedRiskColumns = MedRiskColumns()) -> int:
    x = np.asarray(x, dtype=int).reshape(-1)
    critical = ((x[cols.chest_pain] and x[cols.abnormal_ecg] and x[cols.elevated_troponin])
                or (x[cols.low_oxygen] and x[cols.elevated_hr]))
    if critical:
        return 3
    high = ((x[cols.chest_pain] and x[cols.elevated_troponin])
            or (x[cols.low_oxygen] and x[cols.age_over_50]))
    if high:
        return 2
    moderate = (x[cols.elevated_troponin] or x[cols.abnormal_ecg]
                or x[cols.chest_pain])
    if moderate:
        return 1
    return 0


def make_med_risk(n: int = 2000, seed: int = 0, noise: float = 0.05,
                  base_rates: dict | None = None) -> Tuple[np.ndarray, np.ndarray, MedRiskColumns]:
    cols = MedRiskColumns()
    rng = np.random.default_rng(seed)
    rates = {
        cols.high_bp: 0.35, cols.elevated_hr: 0.25,
        cols.high_glucose: 0.30, cols.abnormal_ecg: 0.15,
        cols.chest_pain: 0.10, cols.family_history: 0.40,
        cols.age_over_50: 0.50, cols.smoker: 0.20,
        cols.low_oxygen: 0.08, cols.elevated_troponin: 0.07,
    }
    if base_rates is not None:
        rates.update(base_rates)
    X = np.zeros((n, cols.n_features), dtype=np.int8)
    for j in range(cols.n_features):
        X[:, j] = (rng.random(n) < rates[j]).astype(np.int8)
    y = np.array([med_risk_oracle(X[i], cols) for i in range(n)], dtype=np.int64)
    if noise > 0:
        # Stochastically perturb the label to a uniformly-random different class
        flip = rng.random(n) < noise
        rand = rng.integers(0, 4, size=n)
        y_new = np.where((rand == y) & flip, (y + 1) % 4, rand)
        y = np.where(flip, y_new, y).astype(np.int64)
    return X, y, cols


def make_with_drift(n_pre: int = 1000, n_post: int = 1000, seed: int = 0,
                     noise: float = 0.05):
    """Stream that drifts mid-way.  Returns the FULL stream X, y plus
    an index ``drift_at`` marking the start of the post-drift segment.
    Drift = increase prevalence of risk features."""
    X_pre, y_pre, cols = make_med_risk(n=n_pre, seed=seed, noise=noise)
    # Post-drift: triple the prevalence of chest_pain and elevated_troponin.
    base_rates_post = {
        cols.chest_pain: 0.30,
        cols.elevated_troponin: 0.21,
        cols.low_oxygen: 0.24,
    }
    X_post, y_post, _ = make_med_risk(
        n=n_post, seed=seed + 1, noise=noise, base_rates=base_rates_post,
    )
    X = np.concatenate([X_pre, X_post], axis=0)
    y = np.concatenate([y_pre, y_post], axis=0)
    return X, y, cols, n_pre


def split_train_cal_test(X, y, frac_train=0.6, frac_cal=0.2, seed=0):
    rng = np.random.default_rng(seed)
    n = X.shape[0]; idx = rng.permutation(n)
    nt = int(frac_train * n); nc = int(frac_cal * n)
    return (X[idx[:nt]], y[idx[:nt]],
            X[idx[nt:nt+nc]], y[idx[nt:nt+nc]],
            X[idx[nt+nc:]], y[idx[nt+nc:]])
