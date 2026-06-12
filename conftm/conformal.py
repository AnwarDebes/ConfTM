"""Split conformal calibration + prediction sets for ConfTM.

Given a trained ``MultiClassTsetlinMachine``, a calibration set
$(X_{\\text{cal}}, y_{\\text{cal}})$, a nonconformity score kind, and a
target miscoverage level $\\alpha \\in (0, 1)$, ``ConfTM`` exposes:

* ``calibrate(X_cal, y_cal, alpha=0.1)`` -- compute the threshold
  $\\hat q$ such that $\\hat q = \\lceil (1-\\alpha)(n+1) \\rceil / n$
  quantile of calibration nonconformity scores.
* ``predict_set(X)`` -- return a Boolean mask of shape (n, K) where
  entry (i, c) is True iff class c should appear in the prediction set
  for sample i.
* ``empirical_coverage(X, y)`` -- fraction of test samples whose true
  label is in the predicted set.
* ``mean_set_size(X)`` -- mean cardinality of the prediction set.

Under exchangeability between calibration and test points, marginal
coverage $\\Pr[y \\in \\hat C(X)] \\geq 1 - \\alpha$ holds in finite
samples.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .tm import MultiClassTsetlinMachine
from .scores import SCORES, per_class_scores_from_probs


@dataclass
class ConfTM:
    """Conformal wrapper around any MultiClassTsetlinMachine."""

    base: MultiClassTsetlinMachine
    score_kind: str = "negative_softmax"
    alpha: float = 0.1
    q_hat: Optional[float] = None            # calibrated threshold
    n_calibration: int = 0

    # ------------------------------------------------------------------ #
    # Score helpers
    # ------------------------------------------------------------------ #
    def _probs(self, X: np.ndarray) -> np.ndarray:
        if self.score_kind == "vote_deficit":
            # In this case we use vote sums directly, not probs.
            return self.base.vote_sums(X)
        return self.base.predict_proba(X)

    def _labelled_scores(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        probs_or_votes = self._probs(X)
        return SCORES[self.score_kind](probs_or_votes, y)

    def _per_class_scores(self, X: np.ndarray) -> np.ndarray:
        probs_or_votes = self._probs(X)
        return per_class_scores_from_probs(probs_or_votes, self.score_kind)

    # ------------------------------------------------------------------ #
    # Calibration & prediction
    # ------------------------------------------------------------------ #
    def calibrate(self, X_cal: np.ndarray, y_cal: np.ndarray,
                  alpha: Optional[float] = None) -> "ConfTM":
        """Compute the conformal threshold.  Returns self."""
        if alpha is not None:
            self.alpha = float(alpha)
        scores = self._labelled_scores(X_cal, y_cal)
        n = len(scores)
        if n == 0:
            raise ValueError("Empty calibration set")
        q_level = float(np.ceil((1 - self.alpha) * (n + 1)) / n)
        q_level = min(1.0, q_level)
        # Quantile (interpolation='higher' gives the conformal-guaranteed bound)
        self.q_hat = float(np.quantile(scores, q_level, method="higher"))
        self.n_calibration = n
        return self

    def predict_set(self, X: np.ndarray) -> np.ndarray:
        """Return Boolean mask (n, K): True iff class c is in the prediction
        set for sample i."""
        if self.q_hat is None:
            raise RuntimeError("Call calibrate(...) before predict_set(...)")
        per_class = self._per_class_scores(X)
        return per_class <= self.q_hat

    def empirical_coverage(self, X: np.ndarray, y: np.ndarray) -> float:
        sets = self.predict_set(X)
        y = np.asarray(y, dtype=np.int64)
        return float(sets[np.arange(len(y)), y].mean())

    def mean_set_size(self, X: np.ndarray) -> float:
        sets = self.predict_set(X)
        return float(sets.sum(axis=1).mean())

    def predict_point(self, X: np.ndarray) -> np.ndarray:
        """Backwards-compatible point prediction (argmax)."""
        return self.base.predict(X)
