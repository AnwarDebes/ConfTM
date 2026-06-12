"""Adaptive online conformal prediction.

Standard split conformal fails under distribution drift -- the empirical
coverage drifts away from the nominal $1 - \\alpha$.  Gibbs and Cand\\`es
(2021) introduce ``Adaptive Conformal Inference (ACI)`` which updates the
working alpha based on observed coverage failures:

    if y_t in C_alpha_t(x_t):
        alpha_{t+1} = alpha_t + lr * alpha
    else:
        alpha_{t+1} = alpha_t - lr * (1 - alpha)

The running alpha is bounded to $(0, 1)$ and drives a fresh quantile
re-computation on a sliding-window calibration buffer.  In the limit of
long horizons, the average coverage converges to $1 - \\alpha$ regardless
of drift.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .conformal import ConfTM
from .scores import SCORES, per_class_scores_from_probs


@dataclass
class AdaptiveConfTM:
    base_conftm: ConfTM
    learning_rate: float = 0.01
    target_alpha: float = 0.1
    working_alpha: float = field(init=False)
    window_size: int = 500
    cal_scores_window: List[float] = field(default_factory=list)
    cal_labels_window: List[int] = field(default_factory=list)
    coverage_log: List[int] = field(default_factory=list)
    alpha_log: List[float] = field(default_factory=list)

    def __post_init__(self):
        self.working_alpha = self.target_alpha
        self.base_conftm.alpha = self.working_alpha

    # ------------------------------------------------------------------ #
    # Streaming API
    # ------------------------------------------------------------------ #
    def step(self, x: np.ndarray, y_true: int) -> dict:
        """Process one sample.  Returns a dict with prediction set,
        observed coverage indicator, and the alpha used for this step.
        ``y_true`` is needed to update the alpha online; in deployment it
        becomes available after a feedback delay.
        """
        x = np.asarray(x, dtype=np.int8).reshape(1, -1)
        if self.base_conftm.q_hat is None:
            raise RuntimeError("Call seed_calibration(...) first.")

        # Prediction set under current threshold
        pset = self.base_conftm.predict_set(x)[0]
        covered = int(pset[int(y_true)])
        self.coverage_log.append(covered)
        self.alpha_log.append(self.working_alpha)

        # Update working alpha (ACI rule)
        if covered:
            self.working_alpha = (self.working_alpha
                                  + self.learning_rate * self.target_alpha)
        else:
            self.working_alpha = (self.working_alpha
                                  - self.learning_rate * (1.0 - self.target_alpha))
        self.working_alpha = max(1e-3, min(1.0 - 1e-3, self.working_alpha))

        # Add to sliding-window calibration buffer
        probs_or_votes = self.base_conftm._probs(x)
        score = float(SCORES[self.base_conftm.score_kind](probs_or_votes,
                                                          np.array([int(y_true)]))[0])
        self.cal_scores_window.append(score)
        self.cal_labels_window.append(int(y_true))
        if len(self.cal_scores_window) > self.window_size:
            self.cal_scores_window.pop(0)
            self.cal_labels_window.pop(0)

        # Recompute the conformal quantile.
        n = len(self.cal_scores_window)
        q_level = float(np.ceil((1 - self.working_alpha) * (n + 1)) / n)
        q_level = min(1.0, q_level)
        self.base_conftm.q_hat = float(
            np.quantile(np.asarray(self.cal_scores_window, dtype=np.float32),
                        q_level, method="higher"))
        self.base_conftm.alpha = self.working_alpha
        return {
            "prediction_set": pset,
            "covered": covered,
            "alpha_used": self.alpha_log[-1],
            "working_alpha": self.working_alpha,
            "q_hat": self.base_conftm.q_hat,
        }

    def seed_calibration(self, X_cal: np.ndarray, y_cal: np.ndarray) -> "AdaptiveConfTM":
        """Initialise the working buffer and quantile from a held-out
        calibration set."""
        self.base_conftm.alpha = self.target_alpha
        self.base_conftm.calibrate(X_cal, y_cal, alpha=self.target_alpha)
        # Pre-populate the window
        probs_or_votes = self.base_conftm._probs(X_cal)
        scores = SCORES[self.base_conftm.score_kind](probs_or_votes, y_cal)
        for s, y in zip(scores.tolist(), y_cal.tolist()):
            self.cal_scores_window.append(float(s))
            self.cal_labels_window.append(int(y))
        if len(self.cal_scores_window) > self.window_size:
            # Keep most recent items
            self.cal_scores_window = self.cal_scores_window[-self.window_size:]
            self.cal_labels_window = self.cal_labels_window[-self.window_size:]
        self.working_alpha = self.target_alpha
        return self

    def running_coverage(self) -> float:
        if not self.coverage_log:
            return float("nan")
        return float(np.mean(self.coverage_log))
