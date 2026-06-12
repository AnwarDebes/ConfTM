"""Tests for the adaptive (ACI) online conformal."""

import numpy as np
import pytest

from conftm import (
    MultiClassTsetlinMachine, TMConfig, ConfTM, AdaptiveConfTM,
)


def make_stream(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 2, size=(n, 4)).astype(np.int8)
    base = (X[:, 0] ^ X[:, 1]) + 2 * (X[:, 2] ^ X[:, 3])
    y = np.clip(base, 0, 2).astype(np.int64)
    return X, y


def test_adaptive_runs_and_returns_prediction_set():
    X, y = make_stream(seed=0)
    Xtr, ytr = X[:500], y[:500]
    Xc, yc = X[500:700], y[500:700]
    Xstream, ystream = X[700:], y[700:]
    base = MultiClassTsetlinMachine(
        n_classes=3, cfg=TMConfig(n_clauses=40, n_features=4, threshold=15,
                                   s=3.9, seed=0),
    ).fit(Xtr, ytr, epochs=10)
    conf = ConfTM(base=base, score_kind="negative_softmax", alpha=0.1)
    aci = AdaptiveConfTM(base_conftm=conf, target_alpha=0.1,
                          learning_rate=0.02, window_size=200)
    aci.seed_calibration(Xc, yc)
    for i in range(Xstream.shape[0]):
        out = aci.step(Xstream[i], int(ystream[i]))
        assert out["prediction_set"].shape == (3,)
    # Running coverage should be close to 0.9 (target)
    cov = aci.running_coverage()
    assert 0.8 <= cov <= 1.0


def test_adaptive_alpha_stays_in_bounds():
    X, y = make_stream(seed=2)
    Xtr, ytr = X[:300], y[:300]
    Xc, yc = X[300:500], y[300:500]
    Xstream, ystream = X[500:], y[500:]
    base = MultiClassTsetlinMachine(
        n_classes=3, cfg=TMConfig(n_clauses=40, n_features=4, threshold=15,
                                   s=3.9, seed=2),
    ).fit(Xtr, ytr, epochs=8)
    conf = ConfTM(base=base, alpha=0.1)
    aci = AdaptiveConfTM(base_conftm=conf, target_alpha=0.1,
                          learning_rate=0.05, window_size=150)
    aci.seed_calibration(Xc, yc)
    for i in range(Xstream.shape[0]):
        aci.step(Xstream[i], int(ystream[i]))
    assert all(0 < a < 1 for a in aci.alpha_log)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
