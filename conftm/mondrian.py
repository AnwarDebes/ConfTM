"""Mondrian (class-conditional) conformal calibration.

The marginal conformal guarantee
``P(y in C_alpha(x)) >= 1 - alpha`` does not constrain the per-class
coverage, so a rare class can be systematically under-covered.  The
Mondrian variant fits one calibration threshold per class:

* for each class ``c``, compute ``q_hat_c`` from the calibration scores
  of points whose TRUE label is ``c``;
* at test time class ``c`` is included in the prediction set iff its
  per-class score does not exceed ``q_hat_c``.

This gives the strictly stronger guarantee
``P(y in C_alpha(x) | y = c) >= 1 - alpha`` for every class ``c``
(again under exchangeability within each class).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from .tm import MultiClassTsetlinMachine
from .scores import SCORES, per_class_scores_from_probs


@dataclass
class MondrianConfTM:
    base: MultiClassTsetlinMachine
    score_kind: str = "negative_softmax"
    alpha: float = 0.1
    q_hat_per_class: Optional[np.ndarray] = None
    n_calibration_per_class: Optional[np.ndarray] = None

    def _probs(self, X: np.ndarray) -> np.ndarray:
        if self.score_kind == "vote_deficit":
            return self.base.vote_sums(X)
        return self.base.predict_proba(X)

    def calibrate(self, X_cal: np.ndarray, y_cal: np.ndarray,
                  alpha: Optional[float] = None) -> "MondrianConfTM":
        if alpha is not None:
            self.alpha = float(alpha)
        K = self.base.n_classes
        probs = self._probs(X_cal)
        y = np.asarray(y_cal, dtype=np.int64)
        scores_labelled = SCORES[self.score_kind](probs, y)
        q = np.zeros(K, dtype=np.float32)
        n_per = np.zeros(K, dtype=np.int64)
        for c in range(K):
            mask = (y == c)
            n_c = int(mask.sum())
            n_per[c] = n_c
            if n_c == 0:
                q[c] = 1.0          # never include this class (no support)
                continue
            q_level = float(np.ceil((1 - self.alpha) * (n_c + 1)) / n_c)
            q_level = min(1.0, q_level)
            q[c] = float(np.quantile(scores_labelled[mask], q_level, method="higher"))
        self.q_hat_per_class = q
        self.n_calibration_per_class = n_per
        return self

    def predict_set(self, X: np.ndarray) -> np.ndarray:
        if self.q_hat_per_class is None:
            raise RuntimeError("Call calibrate(...) first")
        per_class = per_class_scores_from_probs(self._probs(X), self.score_kind)
        return per_class <= self.q_hat_per_class[None, :]

    def empirical_coverage(self, X: np.ndarray, y: np.ndarray) -> float:
        sets = self.predict_set(X)
        return float(sets[np.arange(len(y)), y].mean())

    def per_class_coverage(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        sets = self.predict_set(X)
        K = self.base.n_classes
        out = np.zeros(K, dtype=np.float32)
        for c in range(K):
            m = (y == c)
            if m.any():
                out[c] = float(sets[m, c].mean())
            else:
                out[c] = float("nan")
        return out

    def mean_set_size(self, X: np.ndarray) -> float:
        return float(self.predict_set(X).sum(axis=1).mean())
