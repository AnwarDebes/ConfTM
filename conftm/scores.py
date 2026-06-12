"""Nonconformity score functions for Conformal Tsetlin Machines.

A nonconformity score $s(x, y)$ measures how *atypical* the pair $(x, y)$
is under the model.  Smaller is more typical.  For split conformal we
compute scores on a held-out calibration set, take the $\\lceil
(1-\\alpha)(n+1) \\rceil / n$ quantile, and at test time include a class
$y$ in the prediction set iff its score does not exceed the quantile.

We provide three TM-native scores.  All take per-class votes / probs of
shape ``(n, K)`` and per-sample labels of shape ``(n,)`` and return a
length-$n$ array of nonconformity scores for the *labelled* class on each
sample (i.e.\ the calibration scores used to compute the quantile).
"""

from __future__ import annotations

from typing import Callable

import numpy as np


def vote_deficit(votes: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``s = (1 - v_y) / 2`` where ``v_y`` is the clipped vote share in
    ``[-1, 1]``.  Maximum confidence in y -> s = 0; maximum confidence
    against -> s = 1."""
    votes = np.asarray(votes, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    return (1.0 - votes[np.arange(len(y)), y]) / 2.0


def negative_softmax_prob(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``s = 1 - softmax_y``.  Standard classification nonconformity."""
    probs = np.asarray(probs, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    return 1.0 - probs[np.arange(len(y)), y]


def aps_score(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Adaptive Prediction Sets (Romano et al. 2020).  Cumulative softmax
    until the true class is reached, with randomisation.  We use the
    deterministic variant for simplicity."""
    probs = np.asarray(probs, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    order = np.argsort(-probs, axis=1)                  # descending
    cum = np.cumsum(np.take_along_axis(probs, order, axis=1), axis=1)
    # Position of true label in sorted order
    rank = np.argmax(order == y[:, None], axis=1)
    return cum[np.arange(len(y)), rank]


# Public registry
SCORES: dict[str, Callable] = {
    "vote_deficit":         vote_deficit,
    "negative_softmax":     negative_softmax_prob,
    "aps":                  aps_score,
}


def per_class_scores_from_probs(probs: np.ndarray, kind: str) -> np.ndarray:
    """At test time we need the score of EVERY candidate class, not just
    the labelled one, to decide which classes to include in the
    prediction set.  Returns shape (n, K)."""
    probs = np.asarray(probs, dtype=np.float32)
    if kind == "vote_deficit":
        # vote_deficit applied per class
        return (1.0 - probs) / 2.0
    if kind == "negative_softmax":
        return 1.0 - probs
    if kind == "aps":
        n, K = probs.shape
        out = np.zeros_like(probs)
        for i in range(n):
            order = np.argsort(-probs[i])
            cum = np.cumsum(probs[i, order])
            # rank for each candidate class
            rank = np.argsort(order)         # position of each class in sorted order
            out[i] = cum[rank]
        return out
    raise ValueError(f"unknown score kind: {kind}")
