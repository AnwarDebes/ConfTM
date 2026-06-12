"""Tests for Mondrian class-conditional conformal."""

import numpy as np
import pytest

from conftm import MultiClassTsetlinMachine, TMConfig, MondrianConfTM


def make_imbalanced_3class(n=1800, seed=0):
    """Heavy class imbalance: class 0 dominates the data."""
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 2, size=(n, 4)).astype(np.int8)
    base = (X[:, 0] ^ X[:, 1]) + 2 * (X[:, 2] ^ X[:, 3])
    y = np.clip(base, 0, 2).astype(np.int64)
    # Subsample to imbalance
    keep0 = np.where(y == 0)[0]
    keep12 = np.where(y > 0)[0]
    rng.shuffle(keep0); rng.shuffle(keep12)
    keep0 = keep0[: int(0.6 * len(keep0))]
    keep12 = keep12[: int(0.3 * len(keep12))]
    keep = np.concatenate([keep0, keep12])
    rng.shuffle(keep)
    return X[keep], y[keep]


def split_train_cal_test(X, y, frac_train=0.5, frac_cal=0.25, seed=0):
    rng = np.random.default_rng(seed)
    n = X.shape[0]; idx = rng.permutation(n)
    nt = int(frac_train * n); nc = int(frac_cal * n)
    return (X[idx[:nt]], y[idx[:nt]],
            X[idx[nt:nt+nc]], y[idx[nt:nt+nc]],
            X[idx[nt+nc:]], y[idx[nt+nc:]])


def test_mondrian_per_class_coverage_meets_target():
    X, y = make_imbalanced_3class(seed=0)
    Xtr, ytr, Xc, yc, Xte, yte = split_train_cal_test(X, y, seed=0)
    base = MultiClassTsetlinMachine(
        n_classes=3, cfg=TMConfig(n_clauses=40, n_features=4, threshold=15,
                                   s=3.9, seed=0),
    ).fit(Xtr, ytr, epochs=10)
    alpha = 0.10
    m = MondrianConfTM(base=base, alpha=alpha).calibrate(Xc, yc)
    per_class = m.per_class_coverage(Xte, yte)
    # Each non-empty class should hit at least target - tol
    for c in range(3):
        n_c = int((yte == c).sum())
        if n_c == 0:
            continue
        tol = 4.0 / np.sqrt(max(1, n_c))
        assert per_class[c] >= (1 - alpha) - tol, (
            f"Class {c}: coverage {per_class[c]:.3f} < {1-alpha:.3f} (n={n_c})"
        )


def test_mondrian_consistent_with_marginal():
    X, y = make_imbalanced_3class(seed=1)
    Xtr, ytr, Xc, yc, Xte, yte = split_train_cal_test(X, y, seed=1)
    base = MultiClassTsetlinMachine(
        n_classes=3, cfg=TMConfig(n_clauses=40, n_features=4, threshold=15,
                                   s=3.9, seed=1),
    ).fit(Xtr, ytr, epochs=10)
    m = MondrianConfTM(base=base, alpha=0.1).calibrate(Xc, yc)
    marg = m.empirical_coverage(Xte, yte)
    # Marginal coverage of Mondrian should also exceed 1 - alpha (weakly).
    n_te = Xte.shape[0]; tol = 3.0 / np.sqrt(n_te)
    assert marg >= 0.9 - tol


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
