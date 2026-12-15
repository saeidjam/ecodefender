from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Dict, Optional

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from .autoencoder import AEConfig, DenseAE, quantize_int8
from .fusion import QuantileNormalizer, calibrate_threshold, fuse, select_alpha
from .gate import UncertaintyGate
from .isolation import ExtendedIsolationForest, IsolationForestVW
from .preprocessing import CompositeTransform, ZScoreTransform


# ---------------------------------------------------------------------------
@dataclass
class HybridConfig:
    transform: str = "composite"          # composite | zscore
    phi_delta: float = 0.5
    phi_eta: float = 0.1
    ae: AEConfig = field(default_factory=AEConfig)
    isolation: str = "vw"                 # vw | uniform | eif
    n_estimators: int = 100
    max_samples: int = 256
    norm_quantiles: tuple = (0.01, 0.99)  # (0, 1) = min-max
    norm_fit: str = "benign"              # fit normalisers on benign dev flows | "all" dev flows
    alpha_grid: tuple = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    beta: float = 0.05
    gate: bool = False
    delta: float = 0.005
    backend: str = "numpy"                # numpy | torch
    seed: int = 42


class HybridDetector:
    name = "hybrid"

    def __init__(self, cfg: Optional[HybridConfig] = None, name: Optional[str] = None):
        self.cfg = cfg or HybridConfig()
        if name:
            self.name = name
        self.phi = None; self.ae = None; self.iforest = None
        self.norm_e = None; self.norm_s = None
        self.alpha = None; self.tau = None; self.gate: Optional[UncertaintyGate] = None
        self.alpha_table_ = []

    # ------------------------------------------------------------------ fit
    def fit(self, X_benign: np.ndarray, verbose: bool = False) -> "HybridDetector":
        c = self.cfg
        self.phi = (CompositeTransform(delta=c.phi_delta, eta=c.phi_eta) if c.transform == "composite"
                    else ZScoreTransform())
        Xp = self.phi.fit_transform(X_benign)
        ae_cfg = AEConfig(**{**asdict(c.ae), "seed": c.seed})
        if c.backend == "torch":
            from .torch_backend import train_torch
            self.ae = train_torch(Xp, ae_cfg, verbose=verbose)
        else:
            self.ae = DenseAE(cfg=ae_cfg).init().fit(Xp, verbose=verbose)
        Z = self.ae.encode(Xp)
        if c.isolation == "eif":
            self.iforest = ExtendedIsolationForest(c.n_estimators, c.max_samples, seed=c.seed).fit(Z)
        else:
            self.iforest = IsolationForestVW(c.n_estimators, c.max_samples,
                                             weighting="variance" if c.isolation == "vw" else "uniform",
                                             seed=c.seed).fit(Z)
        return self

    # --------------------------------------------------------------- scores
    def raw_scores(self, X: np.ndarray):
        Xp = self.phi.transform(X)
        Z = self.ae.encode(Xp)
        e = self.ae.reconstruction_error(Xp, Z)
        s = self.iforest.score(Z)
        return e, s

    def calibrate(self, X_dev: np.ndarray, y_dev: np.ndarray) -> "HybridDetector":
        c = self.cfg
        e, s = self.raw_scores(X_dev)
        lo, hi = c.norm_quantiles
        ref = (np.asarray(y_dev) == 0) if c.norm_fit == "benign" else np.ones(len(e), bool)
        self.norm_e = QuantileNormalizer(lo, hi).fit(e[ref])
        self.norm_s = QuantileNormalizer(lo, hi).fit(s[ref])
        en, sn = self.norm_e(e), self.norm_s(s)
        self.alpha, self.tau, self.alpha_table_ = select_alpha(en, sn, y_dev, c.alpha_grid, c.beta)
        if c.gate and self.alpha > 0:
            self.gate = UncertaintyGate(self.alpha, self.tau).calibrate(en, sn, y_dev, c.beta, c.delta)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        if self.gate is not None:
            return self.decide(X)[2]
        e, s = self.raw_scores(X)
        return fuse(self.norm_e(e), self.norm_s(s), self.alpha)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.gate is not None:
            return self.decide(X)[0]
        return (self.score(X) >= self.tau).astype(np.int8)

    def decide(self, X: np.ndarray):
        """Gated inference: the IF is traversed only for escalated flows.

        Returns (decision, route, gated_score).
        """
        Xp = self.phi.transform(X)
        Z = self.ae.encode(Xp)
        en = self.norm_e(self.ae.reconstruction_error(Xp, Z))
        return self.gate.decide(en, lambda m: self.norm_s(self.iforest.score(Z[m])))

    # ------------------------------------------------------------ profiling
    def profile_stages(self, X: np.ndarray, batch: int = 64, repeats: int = 5) -> Dict[str, float]:
        """Per-flow CPU service time (microseconds) for each stage (Table 'stages')."""
        X = np.asarray(X)[: max(batch, (len(X) // batch) * batch)]
        t = {k: 0.0 for k in ("phi", "encoder", "decoder_score", "iforest", "fusion", "gate")}
        n = 0
        for _ in range(repeats):
            for i in range(0, len(X), batch):
                xb = X[i:i + batch]
                t0 = time.perf_counter(); xp = self.phi.transform(xb)
                t1 = time.perf_counter(); z = self.ae.encode(xp)
                t2 = time.perf_counter(); e = self.ae.reconstruction_error(xp, z); en = self.norm_e(e)
                t3 = time.perf_counter(); sn = self.norm_s(self.iforest.score(z))
                t4 = time.perf_counter(); F = fuse(en, sn, self.alpha); _ = F >= self.tau
                t5 = time.perf_counter()
                if self.gate is not None:
                    _ = (en < self.gate.ell) | (en >= self.gate.u)
                t6 = time.perf_counter()
                for k, a, b in (("phi", t0, t1), ("encoder", t1, t2), ("decoder_score", t2, t3),
                                ("iforest", t3, t4), ("fusion", t4, t5), ("gate", t5, t6)):
                    t[k] += b - a
                n += len(xb)
        return {k: 1e6 * v / n for k, v in t.items()}

    # ---------------------------------------------------------- persistence
    def save(self, path: str) -> None:
        st = {}
        st.update(self.phi.state())
        st["transform_kind"] = np.array([0 if isinstance(self.phi, CompositeTransform) else 1])
        st.update(self.ae.state())
        if isinstance(self.iforest, IsolationForestVW):
            st.update(self.iforest.state("if"))
        else:
            raise NotImplementedError("Serialisation is implemented for axis-parallel forests (deployed model).")
        st.update(self.norm_e.state("e")); st.update(self.norm_s.state("s"))
        st["fusion"] = np.array([self.alpha, self.tau])
        if self.gate is not None:
            st.update(self.gate.state())
        np.savez_compressed(path, **st)

    @classmethod
    def load(cls, path: str, name: str = "ecodefender") -> "HybridDetector":
        st = dict(np.load(path))
        d = cls(name=name)
        d.phi = (CompositeTransform.from_state(st) if int(st["transform_kind"][0]) == 0
                 else ZScoreTransform.from_state(st))
        d.ae = DenseAE.from_state(st)
        d.iforest = IsolationForestVW.from_state(st, "if")
        d.norm_e = QuantileNormalizer.from_state(st, "e"); d.norm_s = QuantileNormalizer.from_state(st, "s")
        d.alpha, d.tau = (float(v) for v in st["fusion"])
        if "gate" in st:
            d.gate = UncertaintyGate.from_state(st)
        return d

    def model_bytes(self) -> int:
        return int(4 * self.ae.n_parameters() + self.iforest.model_bytes())


# ---------------------------------------------------------------------------
class SingleScoreDetector:
    """IF on raw (transformed) features, AE-only, or INT8-quantised AE."""

    def __init__(self, kind: str, ae_cfg: Optional[AEConfig] = None, n_estimators: int = 100,
                 max_samples: int = 256, beta: float = 0.05, seed: int = 42, name: Optional[str] = None):
        assert kind in ("if", "ae", "qae")
        self.kind, self.beta, self.seed = kind, beta, seed
        self.name = name or {"if": "IF (raw)", "ae": "AE", "qae": "QAE (INT8)"}[kind]
        self.ae_cfg = ae_cfg or AEConfig(lambda_lat=0.0)
        self.n_estimators, self.max_samples = n_estimators, max_samples
        self.tau = None

    def fit(self, X_benign, verbose=False):
        self.phi = CompositeTransform().fit(X_benign)
        Xp = self.phi.transform(X_benign)
        if self.kind == "if":
            self.model = IsolationForestVW(self.n_estimators, self.max_samples, "uniform", seed=self.seed).fit(Xp)
        else:
            cfg = AEConfig(**{**asdict(self.ae_cfg), "lambda_lat": 0.0, "seed": self.seed})
            ae = DenseAE(cfg=cfg).init().fit(Xp, verbose=verbose)
            self.model = quantize_int8(ae, Xp) if self.kind == "qae" else ae
        return self

    def score(self, X):
        Xp = self.phi.transform(X)
        return self.model.score(Xp) if self.kind == "if" else self.model.reconstruction_error(Xp)

    def calibrate(self, X_dev, y_dev):
        self.tau, _, _ = calibrate_threshold(self.score(X_dev), y_dev, self.beta)
        return self

    def predict(self, X):
        return (self.score(X) >= self.tau).astype(np.int8)

    def model_bytes(self):
        if self.kind == "if":
            return self.model.model_bytes()
        if self.kind == "qae":
            return self.model.model_bytes()
        return 4 * self.model.n_parameters()


class SupervisedRF:
    """Supervised upper reference (NOT label-free): trained on labelled dev data."""
    name = "Random Forest (supervised ref.)"

    def __init__(self, beta=0.05, seed=42):
        self.beta, self.seed = beta, seed

    def fit(self, X_benign, verbose=False):
        return self  # trained in calibrate() on labelled development data

    def calibrate(self, X_dev, y_dev):
        from sklearn.model_selection import cross_val_predict
        Xl = np.log1p(np.abs(X_dev))
        rf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=self.seed, class_weight="balanced")
        oof = cross_val_predict(rf, Xl, y_dev, cv=5, method="predict_proba")[:, 1]   # out-of-fold scores
        self.tau, _, _ = calibrate_threshold(oof, y_dev, self.beta)
        self.rf = rf.fit(Xl, y_dev)
        return self

    def score(self, X):
        return self.rf.predict_proba(np.log1p(np.abs(X)))[:, 1]

    def predict(self, X):
        return (self.score(X) >= self.tau).astype(np.int8)


# ---------------------------------------------------------------------------
def build_detector(name: str, ae: Optional[AEConfig] = None, seed: int = 42, beta: float = 0.05,
                   backend: str = "numpy", **overrides):
    """Factory for every detector and ablation used in the paper."""
    ae = ae or AEConfig()
    base = dict(ae=ae, seed=seed, beta=beta, backend=backend)
    presets = {
        "if": lambda: SingleScoreDetector("if", ae, beta=beta, seed=seed),
        "ae": lambda: SingleScoreDetector("ae", ae, beta=beta, seed=seed),
        "qae": lambda: SingleScoreDetector("qae", ae, beta=beta, seed=seed),
        "ae_if": lambda: HybridDetector(HybridConfig(**{**base, "transform": "zscore", "isolation": "uniform",
                                                       "norm_quantiles": (0.0, 1.0),
                                                       "ae": AEConfig(**{**asdict(ae), "lambda_lat": 0.0})}),
                                        "AE-IF (conv.)"),
        "ae_eif": lambda: HybridDetector(HybridConfig(**{**base, "transform": "zscore", "isolation": "eif",
                                                        "norm_quantiles": (0.0, 1.0),
                                                        "ae": AEConfig(**{**asdict(ae), "lambda_lat": 0.0})}),
                                         "AE-EIF (latent)"),
        "ecodefender_f": lambda: HybridDetector(HybridConfig(**base), "EcoDefender-F"),
        "ecodefender_g": lambda: HybridDetector(HybridConfig(**{**base, "gate": True}), "EcoDefender-G"),
        "rf": lambda: SupervisedRF(beta=beta, seed=seed),
        # ---- cumulative ablations (paper Table 'ablation', top block)
        "abl_conv": lambda: build_detector("ae_if", ae, seed, beta, backend),
        "abl_+phi": lambda: HybridDetector(HybridConfig(**{**base, "isolation": "uniform", "norm_quantiles": (0.0, 1.0),
                                                          "ae": AEConfig(**{**asdict(ae), "lambda_lat": 0.0})}), "+ composite transform"),
        "abl_+lat": lambda: HybridDetector(HybridConfig(**{**base, "isolation": "uniform", "norm_quantiles": (0.0, 1.0)}),
                                           "+ latent compactness"),
        "abl_+vw": lambda: HybridDetector(HybridConfig(**{**base, "norm_quantiles": (0.0, 1.0)}), "+ variance-weighted IF"),
        # ---- leave-one-out ablations (bottom block)
        "loo_phi": lambda: HybridDetector(HybridConfig(**{**base, "transform": "zscore"}), "Eco-F - composite transform"),
        "loo_lat": lambda: HybridDetector(HybridConfig(**{**base, "ae": AEConfig(**{**asdict(ae), "lambda_lat": 0.0})}),
                                          "Eco-F - latent compactness"),
        "loo_vw": lambda: HybridDetector(HybridConfig(**{**base, "isolation": "uniform"}), "Eco-F - variance weighting"),
        "eco_eif": lambda: HybridDetector(HybridConfig(**{**base, "isolation": "eif"}), "Eco-F with EIF"),
    }
    if name not in presets:
        raise KeyError(f"unknown detector {name!r}; choose from {sorted(presets)}")
    det = presets[name]()
    for k, v in overrides.items():
        setattr(det.cfg if hasattr(det, "cfg") else det, k, v)
    return det


LABEL_FREE = ["if", "ae", "qae", "ae_if", "ae_eif", "ecodefender_f", "ecodefender_g"]
ABLATIONS = ["abl_conv", "abl_+phi", "abl_+lat", "abl_+vw", "ecodefender_f", "ecodefender_g",
             "loo_phi", "loo_lat", "loo_vw", "eco_eif"]
