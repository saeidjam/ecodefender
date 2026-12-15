from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score


@dataclass
class QuantileNormalizer:
    """q~ = clip((q - Q_lo) / (Q_hi - Q_lo + eps), 0, 1), fitted on dev scores."""
    lo_q: float = 0.01
    hi_q: float = 0.99
    eps: float = 1e-12
    lo_: float = 0.0
    hi_: float = 1.0

    def fit(self, q: np.ndarray) -> "QuantileNormalizer":
        self.lo_, self.hi_ = (float(v) for v in np.quantile(q, [self.lo_q, self.hi_q]))
        return self

    def __call__(self, q: np.ndarray) -> np.ndarray:
        return np.clip((q - self.lo_) / (self.hi_ - self.lo_ + self.eps), 0.0, 1.0)

    def state(self, prefix: str) -> Dict[str, np.ndarray]:
        return {f"{prefix}_norm": np.array([self.lo_q, self.hi_q, self.lo_, self.hi_])}

    @classmethod
    def from_state(cls, st, prefix: str) -> "QuantileNormalizer":
        lo_q, hi_q, lo, hi = (float(v) for v in st[f"{prefix}_norm"])
        return cls(lo_q=lo_q, hi_q=hi_q, lo_=lo, hi_=hi)


def calibrate_threshold(score: np.ndarray, y: np.ndarray, beta: float = 0.05) -> Tuple[float, float, float]:
    """tau* = argmax TPR s.t. FPR <= beta (Eq. tau*). Ties -> smallest feasible tau.

    Returns (tau, tpr, fpr) on the calibration data.
    """
    score = np.asarray(score); y = np.asarray(y).astype(bool)
    neg = np.sort(score[~y])
    n_neg = len(neg)
    if n_neg == 0:
        raise ValueError("calibration requires benign samples")
    # smallest tau with #(neg >= tau) <= floor(beta * n_neg)
    allowed = int(np.floor(beta * n_neg))
    # candidate: the (n_neg - allowed)-th smallest negative, nudged up
    if allowed >= n_neg:
        tau = float(score.min())
    else:
        tau = float(np.nextafter(neg[n_neg - allowed - 1], np.inf))
    pred = score >= tau
    tpr = float(pred[y].mean()) if y.any() else float("nan")
    fpr = float(pred[~y].mean())
    return tau, tpr, fpr


def fuse(e_n: np.ndarray, s_n: np.ndarray, alpha: float) -> np.ndarray:
    return alpha * e_n + (1.0 - alpha) * s_n


def select_alpha(e_n: np.ndarray, s_n: np.ndarray, y: np.ndarray,
                 grid: Iterable[float] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
                 beta: float = 0.05):
    """Pick alpha* maximising dev AUROC among feasible (alpha, tau*) pairs.

    Returns (alpha*, tau*, table) where table lists every candidate.
    """
    table = []
    for a in grid:
        F = fuse(e_n, s_n, a)
        tau, tpr, fpr = calibrate_threshold(F, y, beta)
        auc = float(roc_auc_score(y, F))
        table.append(dict(alpha=float(a), tau=tau, auroc=auc, tpr=tpr, fpr=fpr, feasible=fpr <= beta))
    feas = [r for r in table if r["feasible"]] or table
    best = max(feas, key=lambda r: (r["auroc"], -abs(r["alpha"] - 0.5)))
    return best["alpha"], best["tau"], table
