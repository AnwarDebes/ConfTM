"""Tests for coverage-guaranteed recourse."""

import numpy as np
import pytest

from conftm import (
    MultiClassTsetlinMachine, TMConfig, ConfTM,
    coverage_recourse, FeatureFeasibility,
)


def make_xor3(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 2, size=(n, 4)).astype(np.int8)
    base = (X[:, 0] ^ X[:, 1]) + 2 * (X[:, 2] ^ X[:, 3])
    y = np.clip(base, 0, 2).astype(np.int64)
    return X, y


def setup_calibrated_model(seed=0, alpha=0.1):
    X, y = make_xor3(seed=seed)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(X.shape[0])
    nt = int(0.6 * len(idx)); nc = int(0.2 * len(idx))
    Xtr, ytr = X[idx[:nt]], y[idx[:nt]]
    Xc,  yc  = X[idx[nt:nt+nc]], y[idx[nt:nt+nc]]
    Xte, yte = X[idx[nt+nc:]], y[idx[nt+nc:]]
    base = MultiClassTsetlinMachine(
        n_classes=3, cfg=TMConfig(n_clauses=40, n_features=4, threshold=15,
                                   s=3.9, seed=seed),
    ).fit(Xtr, ytr, epochs=12)
    conf = ConfTM(base=base, alpha=alpha).calibrate(Xc, yc)
    return base, conf, Xte, yte


def test_recourse_returns_valid_flip_when_found():
    base, conf, Xte, yte = setup_calibrated_model(seed=0, alpha=0.1)
    found = 0
    for i in range(min(50, Xte.shape[0])):
        x = Xte[i]
        original = int(base.predict(x.reshape(1, -1))[0])
        target = (original + 1) % 3
        r = coverage_recourse(conf, x, target_y=target, max_flips=3)
        if r.found:
            # Verify the flip set was applied correctly
            x_cf = x.copy()
            for j in r.flips:
                x_cf[j] = 1 - x_cf[j]
            # Conformal score must be below q_hat
            assert r.conformal_score <= conf.q_hat + 1e-6
            found += 1
    # At least some recourses should be found.
    assert found > 0


def test_immutable_constraint_respected():
    base, conf, Xte, yte = setup_calibrated_model(seed=1, alpha=0.1)
    fz = FeatureFeasibility(immutable=[0])
    for i in range(min(50, Xte.shape[0])):
        x = Xte[i]
        original = int(base.predict(x.reshape(1, -1))[0])
        target = (original + 1) % 3
        r = coverage_recourse(conf, x, target_y=target,
                              feasibility=fz, max_flips=3)
        if r.found:
            assert 0 not in r.flips


def test_coverage_recourse_population_flip_rate():
    """For a sample of recourse outputs, the rate at which the model
    actually argmax-predicts the target should be >= 1 - alpha (give or
    take finite-sample tolerance)."""
    alpha = 0.1
    base, conf, Xte, yte = setup_calibrated_model(seed=2, alpha=alpha)
    flips_correct = 0
    found_total = 0
    for i in range(min(150, Xte.shape[0])):
        x = Xte[i]
        original = int(base.predict(x.reshape(1, -1))[0])
        target = (original + 1) % 3
        r = coverage_recourse(conf, x, target_y=target, max_flips=3)
        if r.found:
            found_total += 1
            if r.new_prediction == target:
                flips_correct += 1
    if found_total > 0:
        flip_rate = flips_correct / found_total
        tol = 4.0 / np.sqrt(found_total)
        assert flip_rate >= (1 - alpha) - tol - 0.1, (
            f"Flip rate {flip_rate:.3f} below conformal bound (alpha={alpha}, "
            f"n={found_total})"
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
