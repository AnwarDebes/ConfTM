"""Coverage-guaranteed counterfactual recourse experiment.

We compare:

* **Naive recourse**: find the smallest flip set such that the model's
  *argmax* on the counterfactual equals the target class.  No coverage
  guarantee.
* **Coverage-guaranteed recourse**: find the smallest flip set such that
  the conformal nonconformity score of the (counterfactual, target)
  pair is below the calibrated threshold.  This carries the conformal
  guarantee that, on average over the data distribution, the model's
  argmax does equal the target with probability $\\geq 1 - \\alpha$.

Headline metric: empirical *flip rate* -- the fraction of recourses
returned that, when realised, actually flip the model's prediction to
the target class.  We expect the naive recourse to come close to 1
(since it explicitly searches for argmax flips) but be brittle to noise;
the coverage-guaranteed variant gives a lower flip rate by construction
(it's allowed to be at most 1 - alpha) but with the formal guarantee.

We report flip rates across alpha values and a small noise model that
randomly inverts one feature per evaluation -- the kind of perturbation
that distinguishes a brittle naive flip from a robust conformal flip.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from conftm import (
    MultiClassTsetlinMachine, TMConfig, ConfTM,
    coverage_recourse,
)
from conftm.data import make_med_risk, split_train_cal_test


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def naive_recourse(base: MultiClassTsetlinMachine, x: np.ndarray,
                    target_y: int, max_flips: int = 3):
    """Smallest flip set that flips the model's argmax to target_y."""
    import itertools
    d = len(x)
    for k in range(1, max_flips + 1):
        for S in itertools.combinations(range(d), k):
            x_cf = x.copy()
            for i in S: x_cf[i] = 1 - x_cf[i]
            if int(base.predict(x_cf.reshape(1, -1))[0]) == target_y:
                return list(S)
    return None


def run_seed(seed: int, alpha: float = 0.1, n: int = 3000, epochs: int = 10,
             noise_eval_p: float = 0.05):
    X, y, _ = make_med_risk(n=n, seed=seed, noise=0.05)
    Xtr, ytr, Xc, yc, Xte, yte = split_train_cal_test(X, y, seed=seed)
    base = MultiClassTsetlinMachine(
        n_classes=4,
        cfg=TMConfig(n_clauses=60, n_features=10, threshold=20, s=3.9, seed=seed),
    ).fit(Xtr, ytr, epochs=epochs)
    conf = ConfTM(base=base, score_kind="negative_softmax",
                  alpha=alpha).calibrate(Xc, yc)

    rng = np.random.default_rng(seed + 99999)
    flips_naive = 0; total_naive = 0
    flips_cov = 0;   total_cov = 0
    flips_naive_noisy = 0
    flips_cov_noisy = 0

    n_attempts = 0
    for i in range(Xte.shape[0]):
        x = Xte[i]
        original = int(base.predict(x.reshape(1, -1))[0])
        target = (original + 1) % 4

        # Naive recourse
        S_naive = naive_recourse(base, x, target_y=target, max_flips=3)
        # Coverage-guaranteed recourse
        r_cov = coverage_recourse(conf, x, target_y=target, max_flips=3)

        n_attempts += 1

        if S_naive is not None:
            total_naive += 1
            x_cf = x.copy()
            for j in S_naive: x_cf[j] = 1 - x_cf[j]
            if int(base.predict(x_cf.reshape(1, -1))[0]) == target:
                flips_naive += 1
            # noisy evaluation -- flip one extra feature randomly
            x_cf_noisy = x_cf.copy()
            for j in range(len(x_cf_noisy)):
                if rng.random() < noise_eval_p:
                    x_cf_noisy[j] = 1 - x_cf_noisy[j]
            if int(base.predict(x_cf_noisy.reshape(1, -1))[0]) == target:
                flips_naive_noisy += 1

        if r_cov.found:
            total_cov += 1
            x_cf = x.copy()
            for j in r_cov.flips: x_cf[j] = 1 - x_cf[j]
            if r_cov.new_prediction == target:
                flips_cov += 1
            x_cf_noisy = x_cf.copy()
            for j in range(len(x_cf_noisy)):
                if rng.random() < noise_eval_p:
                    x_cf_noisy[j] = 1 - x_cf_noisy[j]
            if int(base.predict(x_cf_noisy.reshape(1, -1))[0]) == target:
                flips_cov_noisy += 1

        if total_naive >= 100 and total_cov >= 100:
            break

    return {
        "seed": seed,
        "alpha": alpha,
        "target_coverage": 1 - alpha,
        "n_attempts": n_attempts,
        "naive_recourse": {
            "found": total_naive,
            "flip_rate": flips_naive / max(1, total_naive),
            "flip_rate_under_noise": flips_naive_noisy / max(1, total_naive),
        },
        "coverage_recourse": {
            "found": total_cov,
            "flip_rate": flips_cov / max(1, total_cov),
            "flip_rate_under_noise": flips_cov_noisy / max(1, total_cov),
            "alpha_used": alpha,
            "q_hat": conf.q_hat,
        },
    }


def main(out_path: Path = RESULTS_DIR / "cov_recourse.json",
         seeds=(0, 1, 2), alphas=(0.05, 0.1, 0.2), n=3000, epochs=10):
    all_rows = []
    overall = time.time()
    for alpha in alphas:
        for seed in seeds:
            r = run_seed(seed=seed, alpha=alpha, n=n, epochs=epochs)
            all_rows.append(r)
            print(f"alpha={alpha:.2f} seed={seed}  "
                  f"naive: found={r['naive_recourse']['found']} "
                  f"flip={r['naive_recourse']['flip_rate']:.2f} "
                  f"noisy={r['naive_recourse']['flip_rate_under_noise']:.2f}  "
                  f"cov: found={r['coverage_recourse']['found']} "
                  f"flip={r['coverage_recourse']['flip_rate']:.2f} "
                  f"noisy={r['coverage_recourse']['flip_rate_under_noise']:.2f}")
    print(f"\nTotal: {time.time() - overall:.1f}s")

    summary = {}
    for alpha in alphas:
        rows = [r for r in all_rows if r["alpha"] == alpha]
        for key in ("naive_recourse", "coverage_recourse"):
            flips = [r[key]["flip_rate"] for r in rows]
            flips_noisy = [r[key]["flip_rate_under_noise"] for r in rows]
            found = [r[key]["found"] for r in rows]
            summary[f"alpha={alpha:.2f}/{key}"] = {
                "flip_rate_mean": float(np.mean(flips)),
                "flip_rate_std":  float(np.std(flips)),
                "flip_rate_under_noise_mean": float(np.mean(flips_noisy)),
                "flip_rate_under_noise_std":  float(np.std(flips_noisy)),
                "found_mean": float(np.mean(found)),
            }
    print("\n=== Summary ===")
    for k, v in summary.items():
        print(f"  {k}: clean={v['flip_rate_mean']:.3f}+-{v['flip_rate_std']:.3f}  "
              f"noisy={v['flip_rate_under_noise_mean']:.3f}+-"
              f"{v['flip_rate_under_noise_std']:.3f}  "
              f"found={v['found_mean']:.1f}")
    out_path.write_text(json.dumps({"per_seed": all_rows, "summary": summary},
                                   indent=2))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
