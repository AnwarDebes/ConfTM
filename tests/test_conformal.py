"""Tests for the split-conformal wrapper."""

import numpy as np
import pytest

from conftm import (
    MultiClassTsetlinMachine, TMConfig, ConfTM,
)


def make_3class_dataset(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 2, size=(n, 4)).astype(np.int8)
    # 3 classes derived from XORs
    base = (X[:, 0] ^ X[:, 1]) + 2 * (X[:, 2] ^ X[:, 3])
    y = np.clip(base, 0, 2).astype(np.int64)
    return X, y


def split_train_cal_test(X, y, frac_train=0.6, frac_cal=0.2, seed=0):
    rng = np.random.default_rng(seed)
    n = X.shape[0]; idx = rng.permutation(n)
    nt = int(frac_train * n); nc = int(frac_cal * n)
    return (X[idx[:nt]], y[idx[:nt]],
            X[idx[nt:nt+nc]], y[idx[nt:nt+nc]],
            X[idx[nt+nc:]], y[idx[nt+nc:]])


def test_marginal_coverage_meets_target():
    X, y = make_3class_dataset(seed=0)
    Xtr, ytr, Xc, yc, Xte, yte = split_train_cal_test(X, y, seed=0)
    base = MultiClassTsetlinMachine(
        n_classes=3, cfg=TMConfig(n_clauses=40, n_features=4, threshold=15,
                                   s=3.9, seed=0),
    ).fit(Xtr, ytr, epochs=10)
    for alpha in (0.05, 0.10, 0.20):
        c = ConfTM(base=base, score_kind="negative_softmax", alpha=alpha)
        c.calibrate(Xc, yc)
        cov = c.empirical_coverage(Xte, yte)
        # Empirical coverage should be at least 1 - alpha within finite-sample
        # tolerance (~ 1 / sqrt(n_test)).
        n_te = Xte.shape[0]
        tol = 3.0 / np.sqrt(n_te)
        assert cov >= 1 - alpha - tol, (
            f"alpha={alpha}: empirical coverage {cov:.3f} below {1-alpha:.3f}"
        )


def test_smaller_alpha_yields_larger_sets():
    X, y = make_3class_dataset(seed=1)
    Xtr, ytr, Xc, yc, Xte, yte = split_train_cal_test(X, y, seed=1)
    base = MultiClassTsetlinMachine(
        n_classes=3, cfg=TMConfig(n_clauses=40, n_features=4, threshold=15,
                                   s=3.9, seed=1),
    ).fit(Xtr, ytr, epochs=10)
    sizes = {}
    for alpha in (0.05, 0.20):
        c = ConfTM(base=base, score_kind="negative_softmax", alpha=alpha)
        c.calibrate(Xc, yc)
        sizes[alpha] = c.mean_set_size(Xte)
    assert sizes[0.05] >= sizes[0.20], (
        f"Expected mean set size at alpha=0.05 (>=) >= alpha=0.20: "
        f"{sizes[0.05]} vs {sizes[0.20]}"
    )


def test_three_score_kinds_run():
    X, y = make_3class_dataset(seed=2)
    Xtr, ytr, Xc, yc, Xte, yte = split_train_cal_test(X, y, seed=2)
    base = MultiClassTsetlinMachine(
        n_classes=3, cfg=TMConfig(n_clauses=40, n_features=4, threshold=15,
                                   s=3.9, seed=2),
    ).fit(Xtr, ytr, epochs=8)
    for kind in ("negative_softmax", "vote_deficit", "aps"):
        c = ConfTM(base=base, score_kind=kind, alpha=0.10).calibrate(Xc, yc)
        cov = c.empirical_coverage(Xte, yte)
        n_te = Xte.shape[0]
        tol = 3.0 / np.sqrt(n_te)
        assert cov >= 0.90 - tol, (
            f"{kind}: coverage {cov:.3f} below 0.90"
        )


def test_predict_point_matches_underlying_argmax():
    X, y = make_3class_dataset(seed=3)
    Xtr, ytr, Xc, yc, Xte, yte = split_train_cal_test(X, y, seed=3)
    base = MultiClassTsetlinMachine(
        n_classes=3, cfg=TMConfig(n_clauses=40, n_features=4, threshold=15,
                                   s=3.9, seed=3),
    ).fit(Xtr, ytr, epochs=5)
    c = ConfTM(base=base, alpha=0.1).calibrate(Xc, yc)
    assert np.array_equal(c.predict_point(Xte), base.predict(Xte))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
