"""Efficiency experiment.

The conformal coverage guarantee is preserved by the choice of
nonconformity score, but *prediction-set size* depends on it.  A smaller
set at the same coverage is strictly better.  This experiment compares:

1. **Naive top-k cutoff**: at test time include classes whose softmax
   probability is above a fixed threshold ``tau`` chosen to match the
   target coverage on the calibration set.  Has NO finite-sample
   coverage guarantee.
2. **Split conformal (negative_softmax score)**: the canonical choice.
3. **Split conformal (vote_deficit score)**: TM-native variant.
4. **Mondrian conformal**: class-conditional calibration.

For each method we report (coverage, mean set size) at alpha = 0.1.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from conftm import (
    MultiClassTsetlinMachine, TMConfig, ConfTM, MondrianConfTM,
)
from conftm.data import make_med_risk, split_train_cal_test


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def naive_cutoff_evaluate(base, Xc, yc, Xte, yte, target_coverage=0.9):
    """Choose a softmax-probability threshold on the calibration set
    that achieves ``target_coverage`` on the held-out calibration; use it
    on the test set."""
    p_cal = base.predict_proba(Xc)
    cal_max = p_cal[np.arange(len(yc)), yc]
    # Find tau such that fraction of cal labels with p_y(x) >= tau is target_coverage
    tau = float(np.quantile(cal_max, 1.0 - target_coverage))
    p_te = base.predict_proba(Xte)
    sets = p_te >= tau
    cov = float(sets[np.arange(len(yte)), yte].mean())
    size = float(sets.sum(axis=1).mean())
    return cov, size, tau


def run_seed(seed: int, n: int = 3000, epochs: int = 10, alpha: float = 0.1):
    X, y, _ = make_med_risk(n=n, seed=seed, noise=0.05)
    Xtr, ytr, Xc, yc, Xte, yte = split_train_cal_test(X, y, seed=seed)
    base = MultiClassTsetlinMachine(
        n_classes=4,
        cfg=TMConfig(n_clauses=60, n_features=10, threshold=20, s=3.9, seed=seed),
    ).fit(Xtr, ytr, epochs=epochs)
    base_acc = base.score(Xte, yte)

    rows = []

    # Naive cutoff
    cov, size, tau = naive_cutoff_evaluate(base, Xc, yc, Xte, yte,
                                            target_coverage=1 - alpha)
    rows.append({"method": "naive_cutoff", "coverage": cov,
                 "set_size": size, "tau": tau})

    # Split conformal, negative_softmax
    c = ConfTM(base=base, score_kind="negative_softmax",
               alpha=alpha).calibrate(Xc, yc)
    rows.append({"method": "split_neg_softmax",
                 "coverage": c.empirical_coverage(Xte, yte),
                 "set_size": c.mean_set_size(Xte)})

    # Split conformal, vote_deficit
    c = ConfTM(base=base, score_kind="vote_deficit",
               alpha=alpha).calibrate(Xc, yc)
    rows.append({"method": "split_vote_deficit",
                 "coverage": c.empirical_coverage(Xte, yte),
                 "set_size": c.mean_set_size(Xte)})

    # Mondrian conformal
    m = MondrianConfTM(base=base, score_kind="negative_softmax",
                       alpha=alpha).calibrate(Xc, yc)
    rows.append({"method": "mondrian_neg_softmax",
                 "coverage": m.empirical_coverage(Xte, yte),
                 "set_size": m.mean_set_size(Xte)})

    return {"seed": seed, "base_accuracy": base_acc, "alpha": alpha,
            "results": rows}


def main(out_path: Path = RESULTS_DIR / "efficiency.json",
         seeds=(0, 1, 2), n=3000, epochs=10, alpha=0.1):
    all_rows = []
    overall = time.time()
    for seed in seeds:
        r = run_seed(seed=seed, n=n, epochs=epochs, alpha=alpha)
        all_rows.append(r)
        print(f"seed={seed} base_acc={r['base_accuracy']:.3f}")
        for row in r["results"]:
            print(f"  {row['method']:24s}  cov={row['coverage']:.3f}  "
                  f"size={row['set_size']:.2f}")
    print(f"\nTotal: {time.time() - overall:.1f}s")

    summary = {}
    methods = {m for r in all_rows for m in [d["method"] for d in r["results"]]}
    for method in sorted(methods):
        rs = [d for r in all_rows for d in r["results"] if d["method"] == method]
        covs = np.array([d["coverage"] for d in rs])
        sizes = np.array([d["set_size"] for d in rs])
        summary[method] = {
            "coverage_mean": float(covs.mean()), "coverage_std": float(covs.std()),
            "size_mean": float(sizes.mean()),    "size_std": float(sizes.std()),
        }
    print("\n=== Summary (alpha = {:.2f}, target coverage = {:.2f}) ===".format(
        alpha, 1 - alpha))
    for k, v in summary.items():
        print(f"  {k:24s}  cov={v['coverage_mean']:.3f}+-{v['coverage_std']:.3f}  "
              f"size={v['size_mean']:.2f}+-{v['size_std']:.2f}")
    out_path.write_text(json.dumps({"per_seed": all_rows, "summary": summary},
                                   indent=2))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
