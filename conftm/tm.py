"""Binary + multi-class Tsetlin Machine.  Self-contained."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .ta import TABank


def to_literals(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.int8)
    if X.ndim != 2:
        raise ValueError("X must be 2-D")
    if not np.all((X == 0) | (X == 1)):
        raise ValueError("X must be binary 0/1")
    return np.concatenate([X, 1 - X], axis=1)


@dataclass
class TMConfig:
    n_clauses: int
    n_features: int
    n_states_per_action: int = 100
    threshold: int = 15
    s: float = 3.9
    seed: int | None = None


class TsetlinMachine:
    """Binary TM, half +polarity / half -polarity."""

    def __init__(self, cfg: TMConfig):
        if cfg.n_clauses % 2 != 0:
            raise ValueError("n_clauses must be even.")
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.bank = TABank(
            n_clauses=cfg.n_clauses,
            n_literals=2 * cfg.n_features,
            n_states_per_action=cfg.n_states_per_action,
            rng=self.rng,
        )
        self.polarity = np.empty(cfg.n_clauses, dtype=np.int8)
        self.polarity[: cfg.n_clauses // 2] = 1
        self.polarity[cfg.n_clauses // 2:] = -1

    def vote_sum_raw(self, literals_row, predict=True) -> int:
        co = self.bank.clause_outputs(literals_row, predict=predict)
        return int((self.polarity.astype(np.int32) * co.astype(np.int32)).sum())

    def predict_one(self, literals_row) -> int:
        return 1 if self.vote_sum_raw(literals_row, predict=True) > 0 else 0

    def _feedback_subset(self, clause_outputs, literals, polarity, ftype, p):
        if p <= 0:
            return
        idx = np.where(self.polarity == polarity)[0]
        if idx.size == 0:
            return
        chosen = self.rng.random(idx.size) < p
        mask = np.zeros(self.cfg.n_clauses, dtype=bool)
        mask[idx[chosen]] = True
        if not mask.any():
            return
        if ftype == "I":
            self.bank.type_I_feedback(clause_outputs, literals,
                                      s=self.cfg.s, feedback_mask=mask)
        else:
            self.bank.type_II_feedback(clause_outputs, literals,
                                       feedback_mask=mask)

    def train_step(self, literals_row, y: int) -> None:
        v = self.vote_sum_raw(literals_row, predict=False)
        co = self.bank.clause_outputs(literals_row, predict=False)
        T = self.cfg.threshold
        v_clip = max(-T, min(T, v))
        if y == 1:
            self._feedback_subset(co, literals_row, +1, "I",
                                  (T - v_clip) / (2.0 * T))
            self._feedback_subset(co, literals_row, -1, "II",
                                  (T + v_clip) / (2.0 * T))
        else:
            self._feedback_subset(co, literals_row, +1, "II",
                                  (T + v_clip) / (2.0 * T))
            self._feedback_subset(co, literals_row, -1, "I",
                                  (T - v_clip) / (2.0 * T))


class MultiClassTsetlinMachine:
    """One-vs-rest multi-class TM.  Per-class binary classifiers; predictions
    via argmax over per-class vote sums."""

    def __init__(self, n_classes: int, cfg: TMConfig):
        self.n_classes = int(n_classes)
        self.cfg = cfg
        base_seed = 0 if cfg.seed is None else int(cfg.seed)
        self.tms = [
            TsetlinMachine(TMConfig(
                n_clauses=cfg.n_clauses,
                n_features=cfg.n_features,
                n_states_per_action=cfg.n_states_per_action,
                threshold=cfg.threshold,
                s=cfg.s,
                seed=(base_seed + c) if cfg.seed is not None else None,
            ))
            for c in range(n_classes)
        ]

    def fit(self, X, y, epochs=10, shuffle=True, verbose=False):
        X = np.asarray(X, dtype=np.int8)
        y = np.asarray(y, dtype=np.int64)
        lits = to_literals(X)
        for c in range(self.n_classes):
            yc = (y == c).astype(np.int8)
            for epoch in range(epochs):
                order = np.arange(lits.shape[0])
                if shuffle:
                    self.tms[c].rng.shuffle(order)
                for i in order:
                    self.tms[c].train_step(lits[i], int(yc[i]))
            if verbose:
                preds = self.predict(X)
                print(f"[MultiClassTM] class {c} done, overall acc={float((preds==y).mean()):.4f}")
        return self

    def vote_sums(self, X) -> np.ndarray:
        """Return (n, n_classes) array of per-class clipped vote sums."""
        X = np.asarray(X, dtype=np.int8)
        lits = to_literals(X)
        T = self.cfg.threshold
        out = np.zeros((lits.shape[0], self.n_classes), dtype=np.float32)
        for c in range(self.n_classes):
            for i in range(lits.shape[0]):
                v = self.tms[c].vote_sum_raw(lits[i], predict=True)
                # Clip and normalise to [-1, 1] for downstream use.
                out[i, c] = max(-1.0, min(1.0, v / T))
        return out

    def predict_proba(self, X) -> np.ndarray:
        """Softmax over clipped vote sums.  Returns (n, n_classes) array
        summing to 1 along axis=1."""
        v = self.vote_sums(X)
        # Numerically-stable softmax.
        v = v - v.max(axis=1, keepdims=True)
        e = np.exp(v * 4.0)               # temperature 1/4 to sharpen
        return e / (e.sum(axis=1, keepdims=True) + 1e-12)

    def predict(self, X) -> np.ndarray:
        return np.argmax(self.vote_sums(X), axis=1).astype(np.int64)

    def score(self, X, y) -> float:
        return float((self.predict(X) == y).mean())
