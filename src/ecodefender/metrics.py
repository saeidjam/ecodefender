from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def prec_at_prevalence(tpr, fpr, pi: float):
    tpr = np.asarray(tpr, float); fpr = np.asarray(fpr, float)
    den = pi * tpr + (1 - pi) * fpr
    return np.where(den > 0, pi * tpr / np.where(den > 0, den, 1.0), 1.0)


def f1_at_prevalence(tpr: float, fpr: float, pi: float) -> float:
    p = float(prec_at_prevalence(tpr, fpr, pi))
    return 0.0 if p + tpr == 0 else 2 * p * tpr / (p + tpr)


def pr_auc_at_prevalence(y: np.ndarray, score: np.ndarray, pi: float) -> float:
    """Area under the precision-recall curve re-weighted to prevalence pi."""
    fpr, tpr, _ = roc_curve(y, score)
    prec = prec_at_prevalence(tpr, fpr, pi)
    # step-wise integration over recall (average-precision style)
    order = np.argsort(tpr, kind="mergesort")
    r, p = tpr[order], prec[order]
    return float(np.sum(np.diff(np.concatenate([[0.0], r])) * p))


def detection_report(y: np.ndarray, score: np.ndarray, pred: np.ndarray, pi: float = 0.10) -> Dict[str, float]:
    y = np.asarray(y).astype(bool); pred = np.asarray(pred).astype(bool)
    tpr = float(pred[y].mean()); fpr = float(pred[~y].mean())
    return dict(
        auroc=float(roc_auc_score(y, score)),
        pr_auc_pi=pr_auc_at_prevalence(y, score, pi),
        tpr=tpr, fpr=fpr,
        prec_pi=float(prec_at_prevalence(tpr, fpr, pi)),
        f1_pi=f1_at_prevalence(tpr, fpr, pi),
        n_benign=int((~y).sum()), n_attack=int(y.sum()),
        fp=int(pred[~y].sum()), tp=int(pred[y].sum()),
    )
