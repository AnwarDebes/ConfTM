"""Coverage-guaranteed counterfactual recourse.

A classical counterfactual recourse procedure returns a flip set ``S``
such that the *model's argmax* on ``x oplus_S`` equals the target class
``y'``.  But that guarantee is only as strong as the model's calibration:
if the model is over-confident, a flipped-but-borderline sample may
revert under any perturbation, and the recourse fails in practice.

ConfTM gives us a *finite-sample probabilistic* version of the recourse
guarantee.  We compute the conformal nonconformity score of the
counterfactual point under the target class, and accept the recourse
only if that score is below the calibrated threshold ``q_hat``.  The
conformal exchangeability argument then gives, under the same
assumption used for marginal-coverage,

    P( argmax(x') = y' )  >=  1 - alpha

for any randomly drawn ``(x, y)`` from the same distribution as the
calibration set, *provided* the search algorithm uses only the
calibration-quantile as the acceptance criterion.

This module implements the search:

    coverage_recourse(model, conftm, x, target_y, alpha, max_flips,
                       feasibility=None)

It returns the first feasible flip set whose conformal score is below
``q_hat``, otherwise ``None``.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .tm import MultiClassTsetlinMachine
from .conformal import ConfTM


@dataclass
class CoverageRecourse:
    """Result of a coverage-guaranteed recourse search."""
    flips: List[int]
    cost: float
    new_prediction: int
    target_prediction: int
    conformal_score: float
    q_hat: float
    alpha: float
    found: bool


@dataclass
class FeatureFeasibility:
    """Per-feature feasibility specification (same as CCTM's)."""
    immutable: List[int] = None
    monotone_up: List[int] = None
    monotone_down: List[int] = None
    cost: Optional[List[float]] = None

    def __post_init__(self):
        if self.immutable is None: self.immutable = []
        if self.monotone_up is None: self.monotone_up = []
        if self.monotone_down is None: self.monotone_down = []

    def allowed_flip(self, i: int, v: int) -> bool:
        if i in self.immutable:
            return False
        if i in self.monotone_up and v == 1:
            return False
        if i in self.monotone_down and v == 0:
            return False
        return True

    def flip_cost(self, i: int) -> float:
        return 1.0 if self.cost is None else float(self.cost[i])


def coverage_recourse(
    conftm: ConfTM,
    x: np.ndarray,
    target_y: int,
    feasibility: Optional[FeatureFeasibility] = None,
    max_flips: int = 4,
) -> CoverageRecourse:
    """Search for a flip set so the conformal score at the counterfactual
    is below ``conftm.q_hat``.

    Returns the first such flip set in increasing-cardinality / increasing-cost
    order, otherwise a ``found=False`` placeholder.
    """
    if conftm.q_hat is None:
        raise RuntimeError("ConfTM must be calibrated before coverage_recourse.")
    x = np.asarray(x, dtype=np.int8)
    d = len(x)
    allowed = [i for i in range(d)
               if (feasibility is None or feasibility.allowed_flip(i, int(x[i])))]
    costs = {i: (feasibility.flip_cost(i) if feasibility is not None else 1.0)
             for i in allowed}

    def score_of(x_cf: np.ndarray) -> float:
        # Per-class conformal score for the target class
        probs_or_votes = conftm._probs(x_cf.reshape(1, -1))
        from .scores import per_class_scores_from_probs
        per_class = per_class_scores_from_probs(probs_or_votes,
                                                 conftm.score_kind)
        return float(per_class[0, target_y])

    for k in range(1, max_flips + 1):
        subsets = list(itertools.combinations(allowed, k))
        subsets.sort(key=lambda S: sum(costs[i] for i in S))
        for S in subsets:
            x_cf = x.copy()
            for i in S:
                x_cf[i] = 1 - x_cf[i]
            sc = score_of(x_cf)
            if sc <= conftm.q_hat:
                pred = int(conftm.base.predict(x_cf.reshape(1, -1))[0])
                return CoverageRecourse(
                    flips=list(S),
                    cost=float(sum(costs[i] for i in S)),
                    new_prediction=pred,
                    target_prediction=int(target_y),
                    conformal_score=sc,
                    q_hat=float(conftm.q_hat),
                    alpha=float(conftm.alpha),
                    found=True,
                )

    return CoverageRecourse(
        flips=[], cost=float("inf"),
        new_prediction=-1, target_prediction=int(target_y),
        conformal_score=float("nan"),
        q_hat=float(conftm.q_hat),
        alpha=float(conftm.alpha),
        found=False,
    )
