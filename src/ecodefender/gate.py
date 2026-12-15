from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional

import numpy as np

EXIT_BENIGN, ESCALATE, EXIT_ALARM = 0, 1, 2


def exact_bounds(alpha: float, tau: float):
    """Return (ell, upper_exact) of Proposition 1."""
    if alpha <= 0:
        raise ValueError("gating on the stage-1 score requires alpha > 0")
    return (tau - (1.0 - alpha)) / alpha, tau / alpha


def route(e_n: np.ndarray, ell: float, u: float) -> np.ndarray:
    """Route each flow: 0 = benign exit, 1 = escalate to stage 2, 2 = early alarm."""
    r = np.full(e_n.shape, ESCALATE, np.int8)
    r[e_n < ell] = EXIT_BENIGN
    r[e_n >= u] = EXIT_ALARM
    return r


def hoeffding_overhead_bound(k_exceed: int, n_benign: int, grid_size: int, gamma: float = 0.05) -> float:
    """Prop. 4: P(FPR_G - FPR_F <= k/n + sqrt(ln(|U|/gamma) / (2n))) >= 1 - gamma."""
    return k_exceed / n_benign + math.sqrt(math.log(grid_size / gamma) / (2.0 * n_benign))


def clopper_pearson_upper(k: int, n: int, gamma: float = 0.05) -> float:
    """One-sided (1 - gamma) Clopper-Pearson upper bound (tighter than Hoeffding)."""
    from scipy.stats import beta as _beta
    return 1.0 if k >= n else float(_beta.ppf(1 - gamma, k + 1, n - k))


def expected_cost(rho_b: float, rho_a: float, pi, c_phi: float, c1: float, c2: float, c_g: float):
    """Prop. 3 cost model (works with scalar or array pi)."""
    pi = np.asarray(pi, dtype=float)
    return c_phi + c1 + c_g + ((1 - pi) * rho_b + pi * rho_a) * c2


@dataclass
class UncertaintyGate:
    alpha: float
    tau: float
    u: Optional[float] = None
    ell: float = field(init=False)
    upper_exact: float = field(init=False)
    calibration_: List[Dict] = field(default_factory=list)

    def __post_init__(self):
        self.ell, self.upper_exact = exact_bounds(self.alpha, self.tau)
        if self.u is None:
            self.u = min(self.upper_exact, 1.0 + 1e-9)

    # ------------------------------------------------------------ inference
    def decide(self, e_n: np.ndarray, s_n_fn):
        """Gated decisions. ``s_n_fn(mask)`` must return normalised stage-2
        scores for the escalated subset only (this is where savings happen).

        Returns (decision, route, gated_score).
        ``gated_score`` equals F on escalated flows, the lower bound alpha*e~
        on benign exits and the upper bound alpha*e~ + 1 - alpha on early
        alarms; it is a valid ranking score for AUROC of the gated detector.
        """
        r = route(e_n, self.ell, self.u)
        esc = r == ESCALATE
        dec = (r == EXIT_ALARM).astype(np.int8)
        score = self.alpha * e_n + np.where(r == EXIT_ALARM, 1.0 - self.alpha, 0.0)
        if esc.any():
            s_esc = s_n_fn(esc)
            F_esc = self.alpha * e_n[esc] + (1.0 - self.alpha) * s_esc
            dec[esc] = (F_esc >= self.tau).astype(np.int8)
            score[esc] = F_esc
        return dec, r, score

    # ---------------------------------------------------------- calibration
    def calibrate(self, e_n: np.ndarray, s_n: np.ndarray, y: np.ndarray,
                  beta: float = 0.05, delta: float = 0.005,
                  grid: Optional[Iterable[float]] = None, gamma: float = 0.05) -> "UncertaintyGate":
        """Choose the smallest u on the grid satisfying FPR_G <= beta and
        disagreement(G, F) <= delta on development data (Eq. objective)."""
        y = np.asarray(y).astype(bool)
        F = self.alpha * e_n + (1.0 - self.alpha) * s_n
        full = F >= self.tau
        hi = min(self.upper_exact, 1.0)
        if grid is None:
            grid = np.round(np.arange(max(self.ell, 0.0) + 0.01, hi + 1e-9, 0.01), 4)
        grid = sorted(set(float(g) for g in grid if self.ell < g <= self.upper_exact + 1e-12))
        if not grid:
            grid = [hi]
        n_b = int((~y).sum())
        self.calibration_ = []
        chosen = None
        for u in grid:
            r = route(e_n, self.ell, u)
            dec = np.where(r == EXIT_ALARM, True, np.where(r == ESCALATE, full, False))
            row = dict(
                u=u,
                rho=float((r == ESCALATE).mean()),
                rho_benign=float((r[~y] == ESCALATE).mean()) if n_b else float("nan"),
                rho_attack=float((r[y] == ESCALATE).mean()) if y.any() else float("nan"),
                disagreement=float((dec != full).mean()),
                fpr_gated=float(dec[~y].mean()),
                fpr_full=float(full[~y].mean()),
                tpr_gated=float(dec[y].mean()) if y.any() else float("nan"),
                tpr_full=float(full[y].mean()) if y.any() else float("nan"),
            )
            k = int(((e_n >= u) & ~y).sum())
            row["fpr_overhead_bound_hoeffding"] = hoeffding_overhead_bound(k, n_b, len(grid), gamma)
            row["fpr_overhead_bound_cp"] = clopper_pearson_upper(k, n_b, gamma / len(grid))
            row["feasible"] = row["fpr_gated"] <= beta and row["disagreement"] <= delta
            self.calibration_.append(row)
            if chosen is None and row["feasible"]:
                chosen = u
        self.u = chosen if chosen is not None else min(self.upper_exact, 1.0 + 1e-9)
        return self

    def state(self) -> Dict[str, np.ndarray]:
        return {"gate": np.array([self.alpha, self.tau, self.u])}

    @classmethod
    def from_state(cls, st) -> "UncertaintyGate":
        a, t, u = (float(v) for v in st["gate"])
        return cls(alpha=a, tau=t, u=u)
