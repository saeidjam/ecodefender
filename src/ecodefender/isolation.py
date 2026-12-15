from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

EULER = 0.5772156649015329


def c_factor(n) -> np.ndarray:
    """Average path length of an unsuccessful BST search, c(n)."""
    n = np.asarray(n, dtype=np.float64)
    out = np.zeros_like(n)
    m = n > 2
    out[m] = 2.0 * (np.log(n[m] - 1.0) + EULER) - 2.0 * (n[m] - 1.0) / n[m]
    out[n == 2] = 1.0
    return out


@dataclass
class _Trees:
    feature: np.ndarray     # (T, M) int16, -1 for leaf
    threshold: np.ndarray   # (T, M) float32
    left: np.ndarray        # (T, M) int32
    right: np.ndarray       # (T, M) int32
    leaf_value: np.ndarray  # (T, M) float32 = depth + c(size) at leaves


@dataclass
class IsolationForestVW:
    n_estimators: int = 100
    max_samples: int = 256
    weighting: str = "variance"     # "variance" | "uniform"
    eps_v: float = 1e-6
    seed: int = 42
    trees_: Optional[_Trees] = None
    p_: Optional[np.ndarray] = None
    max_depth_: int = 0
    n_sub_: int = 0

    def fit(self, Z: np.ndarray) -> "IsolationForestVW":
        Z = np.asarray(Z, np.float64)
        rng = np.random.default_rng(self.seed)
        n, d = Z.shape
        self.n_sub_ = min(self.max_samples, n)
        self.max_depth_ = int(np.ceil(np.log2(max(self.n_sub_, 2))))
        if self.weighting == "variance":
            w = Z.var(0) + self.eps_v
        elif self.weighting == "uniform":
            w = np.ones(d)
        else:
            raise ValueError(self.weighting)
        self.p_ = w / w.sum()
        M = 2 ** (self.max_depth_ + 1)
        T = self.n_estimators
        feat = -np.ones((T, M), np.int16); thr = np.zeros((T, M), np.float32)
        lef = np.zeros((T, M), np.int32); rig = np.zeros((T, M), np.int32)
        leaf = np.zeros((T, M), np.float32)
        for t in range(T):
            sub = Z[rng.choice(n, self.n_sub_, replace=False)]
            nxt = 1
            stack = [(0, np.arange(self.n_sub_), 0)]
            while stack:
                node, idx, depth = stack.pop()
                if depth >= self.max_depth_ or len(idx) <= 1:
                    leaf[t, node] = depth + c_factor(len(idx)); continue
                pts = sub[idx]
                lo, hi = pts.min(0), pts.max(0)
                active = hi > lo
                if not active.any():
                    leaf[t, node] = depth + c_factor(len(idx)); continue
                pa = self.p_ * active; pa = pa / pa.sum()
                j = rng.choice(d, p=pa)
                s = rng.uniform(lo[j], hi[j])
                go_left = pts[:, j] < s
                feat[t, node] = j; thr[t, node] = s
                lef[t, node] = nxt; rig[t, node] = nxt + 1
                stack.append((nxt, idx[go_left], depth + 1))
                stack.append((nxt + 1, idx[~go_left], depth + 1))
                nxt += 2
        self.trees_ = _Trees(feat, thr, lef, rig, leaf)
        return self

    def path_lengths(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, np.float32)
        tr = self.trees_
        T = tr.feature.shape[0]
        n = len(Z)
        total = np.zeros(n, np.float64)
        rows = np.arange(n)
        for t in range(T):
            node = np.zeros(n, np.int32)
            for _ in range(self.max_depth_ + 1):
                f = tr.feature[t, node]
                internal = f >= 0
                if not internal.any():
                    break
                fi = np.where(internal, f, 0)
                go_left = Z[rows, fi] < tr.threshold[t, node]
                child = np.where(go_left, tr.left[t, node], tr.right[t, node])
                node = np.where(internal, child, node)
            total += tr.leaf_value[t, node]
        return total / T

    def score(self, Z: np.ndarray) -> np.ndarray:
        """Anomaly score s(x) in (0, 1]; higher = more anomalous."""
        return np.power(2.0, -self.path_lengths(Z) / c_factor(self.n_sub_))

    def state(self, prefix: str = "if") -> Dict[str, np.ndarray]:
        tr = self.trees_
        return {f"{prefix}_feature": tr.feature, f"{prefix}_threshold": tr.threshold,
                f"{prefix}_left": tr.left, f"{prefix}_right": tr.right, f"{prefix}_leaf": tr.leaf_value,
                f"{prefix}_p": self.p_, f"{prefix}_meta": np.array([self.max_depth_, self.n_sub_, self.n_estimators])}

    @classmethod
    def from_state(cls, st, prefix: str = "if") -> "IsolationForestVW":
        f = cls()
        f.trees_ = _Trees(st[f"{prefix}_feature"], st[f"{prefix}_threshold"], st[f"{prefix}_left"],
                          st[f"{prefix}_right"], st[f"{prefix}_leaf"])
        f.p_ = st[f"{prefix}_p"]
        f.max_depth_, f.n_sub_, f.n_estimators = (int(v) for v in st[f"{prefix}_meta"])
        return f

    def model_bytes(self) -> int:
        tr = self.trees_
        return int(sum(a.nbytes for a in (tr.feature, tr.threshold, tr.left, tr.right, tr.leaf_value)))


@dataclass
class ExtendedIsolationForest:
    """Extended IF (full extension level): random-hyperplane splits."""
    n_estimators: int = 100
    max_samples: int = 256
    seed: int = 42
    trees_: List[Dict[str, np.ndarray]] = field(default_factory=list)
    max_depth_: int = 0
    n_sub_: int = 0

    def fit(self, Z: np.ndarray) -> "ExtendedIsolationForest":
        Z = np.asarray(Z, np.float64)
        rng = np.random.default_rng(self.seed)
        n, d = Z.shape
        self.n_sub_ = min(self.max_samples, n)
        self.max_depth_ = int(np.ceil(np.log2(max(self.n_sub_, 2))))
        M = 2 ** (self.max_depth_ + 1)
        self.trees_ = []
        for _ in range(self.n_estimators):
            normal = np.zeros((M, d), np.float32); icpt = np.zeros(M, np.float32)
            lef = np.zeros(M, np.int32); rig = np.zeros(M, np.int32)
            is_leaf = np.ones(M, bool); leaf = np.zeros(M, np.float32)
            sub = Z[rng.choice(n, self.n_sub_, replace=False)]
            nxt = 1
            stack = [(0, np.arange(self.n_sub_), 0)]
            while stack:
                node, idx, depth = stack.pop()
                if depth >= self.max_depth_ or len(idx) <= 1:
                    leaf[node] = depth + c_factor(len(idx)); continue
                pts = sub[idx]
                lo, hi = pts.min(0), pts.max(0)
                if not (hi > lo).any():
                    leaf[node] = depth + c_factor(len(idx)); continue
                nv = rng.standard_normal(d)
                p = rng.uniform(lo, hi)
                go_left = (pts - p) @ nv <= 0
                normal[node] = nv; icpt[node] = p @ nv
                is_leaf[node] = False; lef[node] = nxt; rig[node] = nxt + 1
                stack.append((nxt, idx[go_left], depth + 1))
                stack.append((nxt + 1, idx[~go_left], depth + 1))
                nxt += 2
            self.trees_.append(dict(normal=normal, icpt=icpt, left=lef, right=rig, is_leaf=is_leaf, leaf=leaf))
        return self

    def score(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, np.float32)
        n = len(Z); total = np.zeros(n)
        for tr in self.trees_:
            node = np.zeros(n, np.int32)
            for _ in range(self.max_depth_ + 1):
                internal = ~tr["is_leaf"][node]
                if not internal.any():
                    break
                proj = np.einsum("ij,ij->i", Z, tr["normal"][node])
                child = np.where(proj <= tr["icpt"][node], tr["left"][node], tr["right"][node])
                node = np.where(internal, child, node)
            total += tr["leaf"][node]
        return np.power(2.0, -(total / len(self.trees_)) / c_factor(self.n_sub_))

    def model_bytes(self) -> int:
        return int(sum(sum(a.nbytes for a in t.values()) for t in self.trees_))
