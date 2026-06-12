"""ConfTM: Conformal Tsetlin Machine.

A wrapper around any TM-family classifier that produces calibrated
prediction sets with finite-sample coverage guarantees, class-conditional
(Mondrian) calibration, online adaptive variants for streaming data
under distribution drift, and a coverage-guaranteed counterfactual
recourse procedure (composes with CCTM).
"""

from .ta import TABank
from .tm import TsetlinMachine, MultiClassTsetlinMachine, TMConfig, to_literals
from .scores import SCORES, vote_deficit, negative_softmax_prob, aps_score
from .conformal import ConfTM
from .mondrian import MondrianConfTM
from .adaptive import AdaptiveConfTM
from .recourse import (
    CoverageRecourse, FeatureFeasibility, coverage_recourse,
)

__version__ = "0.1.0"

__all__ = [
    "TABank", "TsetlinMachine", "MultiClassTsetlinMachine", "TMConfig",
    "to_literals",
    "SCORES", "vote_deficit", "negative_softmax_prob", "aps_score",
    "ConfTM", "MondrianConfTM", "AdaptiveConfTM",
    "CoverageRecourse", "FeatureFeasibility", "coverage_recourse",
]
