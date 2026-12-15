from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np


@dataclass
class AEConfig:
    layers: Sequence[int] = (8, 32, 16, 8, 16, 32, 8)   # encoder ... latent ... decoder
    latent_index: int = 3                               # index of latent width in `layers`
    lr: float = 1e-3
    betas: Sequence[float] = (0.9, 0.999)
    batch_size: int = 256
    epochs: int = 100
    patience: int = 10
    weight_decay: float = 1e-5
    lambda_lat: float = 0.05
    k_neighbours: int = 5
    val_fraction: float = 0.1
    seed: int = 42


def _xavier(rng, fan_in, fan_out):
    lim = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-lim, lim, size=(fan_in, fan_out)).astype(np.float32)


@dataclass
class DenseAE:
    cfg: AEConfig = field(default_factory=AEConfig)
    W: List[np.ndarray] = field(default_factory=list)
    b: List[np.ndarray] = field(default_factory=list)
    history: Dict[str, List[float]] = field(default_factory=lambda: {"train": [], "val": []})

    # ------------------------------------------------------------------ setup
    def init(self) -> "DenseAE":
        rng = np.random.default_rng(self.cfg.seed)
        L = list(self.cfg.layers)
        self.W = [_xavier(rng, L[i], L[i + 1]) for i in range(len(L) - 1)]
        self.b = [np.zeros(L[i + 1], np.float32) for i in range(len(L) - 1)]
        return self

    @property
    def n_layers(self) -> int:
        return len(self.W)

    def _act(self, i: int) -> bool:
        """ReLU on hidden layers; latent and output layers are linear."""
        last_enc = self.cfg.latent_index - 1
        return i != last_enc and i != self.n_layers - 1

    # ---------------------------------------------------------------- forward
    def encode(self, X: np.ndarray) -> np.ndarray:
        h = np.asarray(X, np.float32)
        for i in range(self.cfg.latent_index):
            h = h @ self.W[i] + self.b[i]
            if self._act(i):
                np.maximum(h, 0, out=h)
        return h

    def decode(self, Z: np.ndarray) -> np.ndarray:
        h = np.asarray(Z, np.float32)
        for i in range(self.cfg.latent_index, self.n_layers):
            h = h @ self.W[i] + self.b[i]
            if self._act(i):
                np.maximum(h, 0, out=h)
        return h

    def reconstruction_error(self, X: np.ndarray, Z: Optional[np.ndarray] = None) -> np.ndarray:
        """Per-flow mean squared reconstruction error e(x) = ||x - g(f(x))||^2 / d."""
        Z = self.encode(X) if Z is None else Z
        R = self.decode(Z) - X
        return np.einsum("ij,ij->i", R, R) / X.shape[1]

    def _forward_cache(self, X):
        acts = [X]; pre = []
        h = X
        for i in range(self.n_layers):
            z = h @ self.W[i] + self.b[i]
            pre.append(z)
            h = np.maximum(z, 0) if self._act(i) else z
            acts.append(h)
        return acts, pre

    # -------------------------------------------------------------- training
    def loss_and_grads(self, X: np.ndarray):
        """Loss and gradients for one mini-batch (exposed for gradient tests)."""
        cfg = self.cfg
        B, d = X.shape
        acts, pre = self._forward_cache(X)
        Xhat = acts[-1]
        Z = acts[cfg.latent_index]
        diff = Xhat - X
        l_rec = float((diff ** 2).sum() / (B * d))
        g_out = 2.0 * diff / (B * d)

        # latent compactness (batch-local kNN, indices treated as constants)
        l_lat = 0.0
        g_lat = np.zeros_like(Z)
        if cfg.lambda_lat > 0 and B > cfg.k_neighbours:
            k = cfg.k_neighbours
            sq = (Z ** 2).sum(1)
            D = sq[:, None] + sq[None, :] - 2 * Z @ Z.T
            np.fill_diagonal(D, np.inf)
            nn = np.argpartition(D, k, axis=1)[:, :k]
            A = np.zeros((B, B), np.float32)
            A[np.repeat(np.arange(B), k), nn.ravel()] = 1.0 / k
            Rz = Z - A @ Z
            l_lat = float((Rz ** 2).sum() / B)
            g_lat = cfg.lambda_lat * (2.0 / B) * (Rz - A.T @ Rz)

        l_wd = float(sum((W ** 2).sum() for W in self.W))
        loss = l_rec + cfg.weight_decay * l_wd + cfg.lambda_lat * l_lat

        gW = [None] * self.n_layers; gb = [None] * self.n_layers
        g = g_out
        for i in reversed(range(self.n_layers)):
            if self._act(i):
                g = g * (pre[i] > 0)
            gW[i] = acts[i].T @ g + 2.0 * cfg.weight_decay * self.W[i]
            gb[i] = g.sum(0)
            g = g @ self.W[i].T
            if i == cfg.latent_index:          # g now w.r.t. acts[latent_index] = Z
                g = g + g_lat
        return loss, dict(rec=l_rec, lat=l_lat, wd=l_wd), gW, gb

    def fit(self, X: np.ndarray, verbose: bool = False) -> "DenseAE":
        cfg = self.cfg
        if not self.W:
            self.init()
        rng = np.random.default_rng(cfg.seed)
        X = np.asarray(X, np.float32)
        idx = rng.permutation(len(X))
        n_val = max(1, int(cfg.val_fraction * len(X)))
        Xv, Xt = X[idx[:n_val]], X[idx[n_val:]]
        b1, b2 = cfg.betas
        mW = [np.zeros_like(w) for w in self.W]; vW = [np.zeros_like(w) for w in self.W]
        mb = [np.zeros_like(v) for v in self.b]; vb = [np.zeros_like(v) for v in self.b]
        t = 0
        best, best_state, bad = np.inf, None, 0
        for ep in range(cfg.epochs):
            perm = rng.permutation(len(Xt))
            tot = 0.0; nb = 0
            for s in range(0, len(Xt), cfg.batch_size):
                xb = Xt[perm[s:s + cfg.batch_size]]
                if len(xb) < 2:
                    continue
                loss, _, gW, gb = self.loss_and_grads(xb)
                t += 1
                for i in range(self.n_layers):
                    for p, g, m, v in ((self.W, gW, mW, vW), (self.b, gb, mb, vb)):
                        m[i] = b1 * m[i] + (1 - b1) * g[i]
                        v[i] = b2 * v[i] + (1 - b2) * g[i] ** 2
                        mh = m[i] / (1 - b1 ** t); vh = v[i] / (1 - b2 ** t)
                        p[i] -= (cfg.lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)
                tot += loss; nb += 1
            val = float(self.reconstruction_error(Xv).mean())
            self.history["train"].append(tot / max(nb, 1)); self.history["val"].append(val)
            if verbose:
                print(f"epoch {ep + 1:3d}  train {tot / max(nb, 1):.5f}  val_rec {val:.5f}")
            if val < best - 1e-7:
                best, bad = val, 0
                best_state = ([w.copy() for w in self.W], [v.copy() for v in self.b])
            else:
                bad += 1
                if bad >= cfg.patience:
                    break
        if best_state is not None:
            self.W, self.b = best_state
        return self

    # ------------------------------------------------------------ persistence
    def state(self) -> Dict[str, np.ndarray]:
        st = {f"ae_W{i}": w for i, w in enumerate(self.W)}
        st.update({f"ae_b{i}": v for i, v in enumerate(self.b)})
        st["ae_layers"] = np.array(self.cfg.layers); st["ae_latent_index"] = np.array(self.cfg.latent_index)
        return st

    @classmethod
    def from_state(cls, st: Dict[str, np.ndarray]) -> "DenseAE":
        layers = tuple(int(v) for v in st["ae_layers"])
        cfg = AEConfig(layers=layers, latent_index=int(st["ae_latent_index"]))
        ae = cls(cfg=cfg)
        n = len(layers) - 1
        ae.W = [st[f"ae_W{i}"].astype(np.float32) for i in range(n)]
        ae.b = [st[f"ae_b{i}"].astype(np.float32) for i in range(n)]
        return ae

    def n_parameters(self) -> int:
        return int(sum(w.size for w in self.W) + sum(v.size for v in self.b))


def quantize_int8(ae: DenseAE, calib_X: np.ndarray) -> "QuantizedAE":
    """Post-training INT8 quantisation (symmetric per-tensor weights, per-layer
    activation scales from calibration data). Emulated in NumPy so that the
    accuracy of the QAE baseline can be measured on any machine; deploy the
    same scales with an integer runtime (e.g. ONNX Runtime) for latency."""
    qW, sW = [], []
    for W in ae.W:
        s = float(np.abs(W).max()) / 127.0 or 1.0
        qW.append(np.clip(np.round(W / s), -127, 127).astype(np.int8)); sW.append(s)
    acts, _ = ae._forward_cache(np.asarray(calib_X, np.float32))
    sA = [float(np.abs(a).max()) / 127.0 or 1.0 for a in acts[:-1]]
    return QuantizedAE(ae=ae, qW=qW, sW=sW, sA=sA)


@dataclass
class QuantizedAE:
    ae: DenseAE
    qW: List[np.ndarray]
    sW: List[float]
    sA: List[float]

    def _run(self, X, start, stop):
        h = np.asarray(X, np.float32)
        for i in range(start, stop):
            qa = np.clip(np.round(h / self.sA[i]), -127, 127).astype(np.int32)
            acc = qa @ self.qW[i].astype(np.int32)                 # int32 accumulate
            h = acc.astype(np.float32) * (self.sA[i] * self.sW[i]) + self.ae.b[i]
            if self.ae._act(i):
                np.maximum(h, 0, out=h)
        return h

    def encode(self, X):
        return self._run(X, 0, self.ae.cfg.latent_index)

    def reconstruction_error(self, X, Z=None):
        Z = self.encode(X) if Z is None else Z
        R = self._run(Z, self.ae.cfg.latent_index, self.ae.n_layers) - X
        return np.einsum("ij,ij->i", R, R) / X.shape[1]

    def model_bytes(self) -> int:
        return int(sum(q.size for q in self.qW) + 4 * sum(b.size for b in self.ae.b) + 4 * (len(self.sW) + len(self.sA)))
