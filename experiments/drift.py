"""Drift experiment.

A 2000-sample stream where the second half undergoes covariate shift
(prevalence of chest_pain, troponin, low_oxygen triples).  We compare
two ConfTM variants:

    * **Static split conformal** -- calibrated once on a held-out pre-drift
      slice, then used unchanged for the rest of the stream.
    * **Adaptive ConfTM (ACI)** -- updates the working alpha online
      based on observed coverage and re-computes the conformal quantile
      from a sliding window.

Headline metric: running coverage trajectory.  Static should drift below
the target during the post-drift segment; ACI should recover.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from conftm import (
    MultiClassTsetlinMachine, TMConfig, ConfTM, AdaptiveConfTM,
)
from conftm.data import make_with_drift


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def run_seed(seed: int, alpha: float = 0.1, n_pre: int = 1500,
             n_post: int = 1500, epochs: int = 10):
    X, y, _, drift_at = make_with_drift(
        n_pre=n_pre, n_post=n_post, seed=seed, noise=0.05,
    )

    # Use the first chunk of pre-drift data to train and calibrate.
    Xtr = X[:int(n_pre * 0.5)];      ytr = y[:int(n_pre * 0.5)]
    Xc  = X[int(n_pre * 0.5):n_pre]; yc  = y[int(n_pre * 0.5):n_pre]
    Xstream = X[n_pre:]; ystream = y[n_pre:]    # exactly the post-drift chunk

    base = MultiClassTsetlinMachine(
        n_classes=4,
        cfg=TMConfig(n_clauses=60, n_features=10, threshold=20, s=3.9, seed=seed),
    ).fit(Xtr, ytr, epochs=epochs)

    # ---- Static conformal: calibrate once, never update ----
    static = ConfTM(base=base, score_kind="negative_softmax",
                    alpha=alpha).calibrate(Xc, yc)
    covered_static = []
    for i in range(Xstream.shape[0]):
        x = Xstream[i].reshape(1, -1)
        pset = static.predict_set(x)[0]
        covered_static.append(int(pset[int(ystream[i])]))

    # ---- Adaptive ConfTM ----
    base_aci = MultiClassTsetlinMachine(
        n_classes=4,
        cfg=TMConfig(n_clauses=60, n_features=10, threshold=20, s=3.9, seed=seed),
    ).fit(Xtr, ytr, epochs=epochs)
    aci = AdaptiveConfTM(
        base_conftm=ConfTM(base=base_aci, score_kind="negative_softmax",
                            alpha=alpha),
        target_alpha=alpha, learning_rate=0.02, window_size=300,
    ).seed_calibration(Xc, yc)
    covered_aci = []
    for i in range(Xstream.shape[0]):
        out = aci.step(Xstream[i], int(ystream[i]))
        covered_aci.append(out["covered"])

    # Running coverage
    def running(cov_list, window=200):
        cov_arr = np.array(cov_list, dtype=np.float32)
        roll = np.array([cov_arr[max(0, i - window + 1): i + 1].mean()
                          for i in range(len(cov_arr))])
        return roll

    roll_static = running(covered_static, window=200)
    roll_aci = running(covered_aci, window=200)

    return {
        "seed": seed,
        "alpha": alpha,
        "drift_index": 0,                          # in the stream (= the start)
        "static_final_coverage": float(np.mean(covered_static)),
        "aci_final_coverage":    float(np.mean(covered_aci)),
        "static_running_coverage": roll_static.tolist(),
        "aci_running_coverage":    roll_aci.tolist(),
        "covered_static": covered_static,
        "covered_aci":    covered_aci,
    }


def main(out_path: Path = RESULTS_DIR / "drift.json",
         seeds=(0, 1, 2), alpha=0.1, n_pre=1500, n_post=1500, epochs=10):
    rows = []
    overall = time.time()
    for seed in seeds:
        r = run_seed(seed=seed, alpha=alpha, n_pre=n_pre, n_post=n_post,
                     epochs=epochs)
        rows.append(r)
        print(f"seed={seed}  static_cov={r['static_final_coverage']:.3f}  "
              f"aci_cov={r['aci_final_coverage']:.3f}")
    print(f"\nTotal: {time.time() - overall:.1f}s")

    summary = {
        "static_coverage_mean": float(np.mean([r["static_final_coverage"] for r in rows])),
        "static_coverage_std":  float(np.std( [r["static_final_coverage"] for r in rows])),
        "aci_coverage_mean":    float(np.mean([r["aci_final_coverage"]    for r in rows])),
        "aci_coverage_std":     float(np.std( [r["aci_final_coverage"]    for r in rows])),
        "target_coverage": 1 - alpha,
    }
    print("\n=== Summary ===")
    for k, v in summary.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")
    out_path.write_text(json.dumps({"per_seed": rows, "summary": summary},
                                   indent=2))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
