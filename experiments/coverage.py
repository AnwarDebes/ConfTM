"""Coverage experiment: empirical marginal coverage at multiple alphas.

We train a MultiClassTsetlinMachine on a synthetic 4-class medical-risk
classification task, calibrate ConfTM on a held-out calibration set, and
report empirical coverage / mean prediction-set size on a held-out test
set across alpha values.

The conformal guarantee says coverage should be >= 1 - alpha.  We check
that empirically across alpha in {0.05, 0.10, 0.20, 0.30}.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List

import numpy as np

from conftm import (
    MultiClassTsetlinMachine, TMConfig, ConfTM, MondrianConfTM,
)
from conftm.data import make_med_risk, split_train_cal_test


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def run_seed(seed: int, n: int = 3000, epochs: int = 10):
    X, y, _ = make_med_risk(n=n, seed=seed, noise=0.05)
    Xtr, ytr, Xc, yc, Xte, yte = split_train_cal_test(X, y, seed=seed)
    base = MultiClassTsetlinMachine(
        n_classes=4,
        cfg=TMConfig(n_clauses=60, n_features=10, threshold=20, s=3.9, seed=seed),
    ).fit(Xtr, ytr, epochs=epochs)
    base_acc = base.score(Xte, yte)

    rows = []
    for alpha in (0.05, 0.10, 0.20, 0.30):
        for kind in ("negative_softmax", "vote_deficit", "aps"):
            c = ConfTM(base=base, score_kind=kind, alpha=alpha).calibrate(Xc, yc)
            cov = c.empirical_coverage(Xte, yte)
            size = c.mean_set_size(Xte)
            rows.append({
                "alpha": alpha, "kind": kind, "variant": "split",
                "empirical_coverage": cov, "mean_set_size": size,
            })
        # Also Mondrian
        m = MondrianConfTM(base=base, score_kind="negative_softmax",
                           alpha=alpha).calibrate(Xc, yc)
        cov = m.empirical_coverage(Xte, yte)
        size = m.mean_set_size(Xte)
        per_cls = m.per_class_coverage(Xte, yte).tolist()
        rows.append({
            "alpha": alpha, "kind": "negative_softmax", "variant": "mondrian",
            "empirical_coverage": cov, "mean_set_size": size,
            "per_class_coverage": per_cls,
        })
    return {"seed": seed, "base_accuracy": base_acc, "results": rows}


def main(out_path: Path = RESULTS_DIR / "coverage.json",
         seeds=(0, 1, 2), n=3000, epochs=10):
    all_rows = []
    overall = time.time()
    for seed in seeds:
        r = run_seed(seed=seed, n=n, epochs=epochs)
        all_rows.append(r)
        print(f"seed={seed} base_acc={r['base_accuracy']:.3f}")
        for row in r["results"]:
            extra = ""
            if "per_class_coverage" in row:
                pc = row["per_class_coverage"]
                extra = f"  per_class={['{:.2f}'.format(p) for p in pc]}"
            print(f"  alpha={row['alpha']:.2f}  {row['variant']:8s}  "
                  f"{row['kind']:18s}  cov={row['empirical_coverage']:.3f}  "
                  f"size={row['mean_set_size']:.2f}{extra}")
    print(f"\nTotal: {time.time() - overall:.1f}s")

    # Aggregate
    summary = {}
    keys = set((r["alpha"], r["kind"], r["variant"])
               for s in all_rows for r in s["results"])
    for (alpha, kind, variant) in sorted(keys):
        rows = [r for s in all_rows for r in s["results"]
                if r["alpha"] == alpha and r["kind"] == kind and r["variant"] == variant]
        covs = np.array([r["empirical_coverage"] for r in rows])
        sizes = np.array([r["mean_set_size"] for r in rows])
        summary[f"alpha={alpha:.2f}/{variant}/{kind}"] = {
            "coverage_mean": float(covs.mean()), "coverage_std": float(covs.std()),
            "size_mean": float(sizes.mean()),    "size_std": float(sizes.std()),
        }
    print("\n=== Summary ===")
    for k, v in summary.items():
        print(f"  {k}: cov={v['coverage_mean']:.3f}+-{v['coverage_std']:.3f}  "
              f"size={v['size_mean']:.2f}+-{v['size_std']:.2f}")

    out_path.write_text(json.dumps({"per_seed": all_rows, "summary": summary},
                                   indent=2))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
