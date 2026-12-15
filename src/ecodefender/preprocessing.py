from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np


@dataclass
class CompositeTransform:
    delta: float = 0.5
    eta: float = 0.1
    eps: float = 1e-8
    weights: Optional[np.ndarray] = None
    stats_: Dict[str, np.ndarray] = field(default_factory=dict)

    def fit(self, X: np.ndarray) -> "CompositeTransform":
        X = np.asarray(X, dtype=np.float64)
        q1, med, q3 = np.percentile(X, [25, 50, 75], axis=0)
        self.stats_ = dict(a=X.min(0), b=X.max(0), mu=X.mean(0), sigma=X.std(0),
                           m=med, r=q3 - q1)
        if self.weights is None:
            self.weights = np.ones(X.shape[1])
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        s = self.stats_
        X = np.asarray(X, dtype=np.float64)
        e = self.eps
        mm = self.weights * (X - s["a"]) / (s["b"] - s["a"] + e)
        lg = self.delta * np.log1p(np.abs(X - s["mu"]) / (s["sigma"] + e))
        rb = self.eta * (X - s["m"]) / (s["r"] + e)
        return (mm + lg + rb).astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def lipschitz_bound(self) -> float:
        """Upper bound on the Euclidean Lipschitz constant of Phi."""
        s, e = self.stats_, self.eps
        per = (self.weights / (s["b"] - s["a"] + e) + self.delta / (s["sigma"] + e)
               + self.eta / (s["r"] + e))
        return float(per.max())

    def state(self) -> Dict[str, np.ndarray]:
        out = {f"phi_{k}": v for k, v in self.stats_.items()}
        out.update(phi_w=self.weights, phi_hyper=np.array([self.delta, self.eta, self.eps]))
        return out

    @classmethod
    def from_state(cls, st: Dict[str, np.ndarray]) -> "CompositeTransform":
        d, eta, eps = st["phi_hyper"]
        t = cls(delta=float(d), eta=float(eta), eps=float(eps), weights=st["phi_w"])
        t.stats_ = {k[4:]: st[k] for k in st if k.startswith("phi_") and k not in ("phi_w", "phi_hyper")}
        return t


@dataclass
class ZScoreTransform:
    """Plain z-score scaling (used by the conventional AE-IF baseline)."""
    eps: float = 1e-8
    stats_: Dict[str, np.ndarray] = field(default_factory=dict)

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.stats_ = dict(mu=X.mean(0), sigma=X.std(0))
        return self

    def transform(self, X):
        s = self.stats_
        return ((np.asarray(X, dtype=np.float64) - s["mu"]) / (s["sigma"] + self.eps)).astype(np.float32)

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def state(self):
        return {f"z_{k}": v for k, v in self.stats_.items()}

    @classmethod
    def from_state(cls, st):
        t = cls(); t.stats_ = {k[2:]: st[k] for k in st if k.startswith("z_")}
        return t
