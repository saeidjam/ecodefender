from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .features import FEATURES

IDX = {f: i for i, f in enumerate(FEATURES)}
BASE = ["bytes_total", "duration", "pkts_in", "pkts_out"]


def recompute_derived(X: np.ndarray) -> np.ndarray:
    X = X.copy()
    X[:, IDX["pkts_in"]] = np.maximum(np.round(X[:, IDX["pkts_in"]]), 0)
    X[:, IDX["pkts_out"]] = np.maximum(np.round(X[:, IDX["pkts_out"]]), 0)
    X[:, IDX["bytes_total"]] = np.maximum(X[:, IDX["bytes_total"]], 0)
    X[:, IDX["duration"]] = np.maximum(X[:, IDX["duration"]], 0)
    pk = X[:, IDX["pkts_in"]] + X[:, IDX["pkts_out"]]
    X[:, IDX["pkts_total"]] = pk
    dur = X[:, IDX["duration"]]
    with np.errstate(divide="ignore", invalid="ignore"):
        X[:, IDX["pkt_rate"]] = np.where(dur > 0, pk / dur, 0.0)
        X[:, IDX["bytes_per_pkt"]] = np.where(pk > 0, X[:, IDX["bytes_total"]] / pk, 0.0)
    return X


def gaussian_noise(X: np.ndarray, level: float, train_sd: np.ndarray, seed: int = 0) -> np.ndarray:
    """x_j <- x_j + level * sd_j * N(0, 1) on base features, then project and recompute."""
    rng = np.random.default_rng(seed)
    Xp = np.asarray(X, float).copy()
    for f in BASE:
        j = IDX[f]
        Xp[:, j] += level * train_sd[j] * rng.standard_normal(len(Xp))
    return recompute_derived(Xp)


@dataclass
class EvasionResult:
    asr: float                     # success among initially detected attacks
    n_initially_detected: int
    n_evaded: int
    queries_used: float
    X_adv: np.ndarray


def query_limited_evasion(X_attack: np.ndarray, predict: Callable[[np.ndarray], np.ndarray],
                          score: Callable[[np.ndarray], np.ndarray], queries: int = 50,
                          max_rel: float = 0.5, seed: int = 0) -> EvasionResult:
    """Score-based black-box random search under problem-space constraints.

    The attacker may only *add* packets, bytes and delay (payload must still be
    delivered): each base quantity is scaled by a factor in [1, 1 + max_rel].
    One query = one detector evaluation per still-detected flow.
    """
    rng = np.random.default_rng(seed)
    X0 = np.asarray(X_attack, float)
    det0 = predict(X0).astype(bool)
    idx = np.flatnonzero(det0)
    Xa = X0.copy()
    best = score(Xa[idx]) if len(idx) else np.array([])
    active = np.ones(len(idx), bool)
    used = np.zeros(len(idx))
    base_cols = [IDX[f] for f in BASE]
    for _ in range(queries):
        if not active.any():
            break
        cur = idx[active]
        cand = X0[cur].copy()
        factors = 1.0 + max_rel * rng.random((len(cur), len(base_cols)))
        cand[:, base_cols] *= factors
        cand = recompute_derived(cand)
        sc = score(cand)
        used[active] += 1
        a_pos = np.flatnonzero(active)
        better = sc < best[a_pos]
        Xa[cur[better]] = cand[better]
        best[a_pos[better]] = sc[better]
        evaded = predict(cand).astype(bool) == 0
        Xa[cur[evaded]] = cand[evaded]
        active[a_pos[evaded]] = False
    n_ev = int((~active).sum())
    return EvasionResult(asr=n_ev / max(len(idx), 1), n_initially_detected=len(idx), n_evaded=n_ev,
                         queries_used=float(used.mean()) if len(used) else 0.0, X_adv=Xa)


def drift_stream(X0: np.ndarray, y0: np.ndarray, X1: np.ndarray, y1: np.ndarray, n_windows: int = 20,
                 window: int = 2000, mode: str = "abrupt", change_point: int = 10, seed: int = 0):
    """Yield (window_index, lambda_t, X, y) from P_t = (1 - lambda_t) P0 + lambda_t P1."""
    rng = np.random.default_rng(seed)
    for t in range(n_windows):
        lam = (1.0 if t >= change_point else 0.0) if mode == "abrupt" else min(1.0, t / max(n_windows - 1, 1))
        n1 = rng.binomial(window, lam); n0 = window - n1
        i0 = rng.integers(0, len(X0), n0); i1 = rng.integers(0, len(X1), n1)
        yield t, lam, np.vstack([X0[i0], X1[i1]]), np.concatenate([y0[i0], y1[i1]])


def renormalise_label_free(detector, X_window: np.ndarray, min_benign: int = 500) -> bool:
    """Re-estimate score quantiles on flows the detector itself labels benign.

    Model parameters, alpha and tau are untouched. Returns True if updated.
    """
    pred = detector.predict(X_window).astype(bool)
    Xb = X_window[~pred]
    if len(Xb) < min_benign:
        return False
    e, s = detector.raw_scores(Xb)
    detector.norm_e.fit(e); detector.norm_s.fit(s)
    return True
