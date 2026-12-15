from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
import yaml

from .features import FeatureMapping, harmonise


@dataclass
class Split:
    X: np.ndarray
    y: np.ndarray
    family: np.ndarray

    def __len__(self) -> int:
        return len(self.y)

    def subset(self, mask: np.ndarray) -> "Split":
        return Split(self.X[mask], self.y[mask], self.family[mask])


@dataclass
class DatasetSplits:
    name: str
    train_benign: Split
    dev: Split
    test: Split
    flag_vocabulary: Optional[Dict[str, int]] = None

    def summary(self) -> pd.DataFrame:
        rows = []
        for part, s in [("train", self.train_benign), ("dev", self.dev), ("test", self.test)]:
            rows.append(dict(split=part, benign=int((s.y == 0).sum()), attack=int((s.y == 1).sum())))
        return pd.DataFrame(rows)


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def read_raw(cfg: Dict, root: Optional[str] = None) -> pd.DataFrame:
    """Read every file matching ``cfg['files']`` (glob, relative to root)."""
    root = root or cfg.get("root", "data")
    pattern = os.path.join(root, cfg["files"])
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(
            f"No files match {pattern!r}. Download the dataset (see README) and set 'root'.")
    usecols = cfg.get("usecols")
    frames = [pd.read_csv(p, usecols=usecols, low_memory=False, **cfg.get("read_csv", {})) for p in paths]
    return pd.concat(frames, ignore_index=True)


def make_splits(df: pd.DataFrame, cfg: Dict, seed: int = 42,
                holdout_family: Optional[str] = None) -> DatasetSplits:
    """Build chronological, leakage-free splits from a raw dataframe."""
    m = FeatureMapping.from_dict(cfg["mapping"])
    sp = cfg.get("splits", {})
    rng = np.random.default_rng(seed)

    order_col = m.order
    if order_col:
        df = df.sort_values(order_col, kind="mergesort").reset_index(drop=True)

    X, y, fam, _, vocab = harmonise(df, m)

    # ---- benign: chronological train / dev / test --------------------------
    b_idx = np.flatnonzero(y == 0)
    fr = sp.get("benign_fractions", [0.6, 0.2, 0.2])
    n_b = len(b_idx)
    n_tr = int(round(fr[0] * n_b)); n_dv = int(round(fr[1] * n_b))
    max_b = sp.get("max_benign_train")
    tr_idx = b_idx[:n_tr]
    if max_b and len(tr_idx) > max_b:
        tr_idx = np.sort(rng.choice(tr_idx, max_b, replace=False))
    dv_b = b_idx[n_tr:n_tr + n_dv]
    te_b = b_idx[n_tr + n_dv:]
    if sp.get("max_benign_dev"):
        dv_b = _cap(dv_b, sp["max_benign_dev"], rng)
    if sp.get("max_benign_test"):
        te_b = _cap(te_b, sp["max_benign_test"], rng)

    # ---- attacks: per-family chronological halves, sub-sampled ---------------
    a_idx = np.flatnonzero(y == 1)
    keep_all = set(sp.get("keep_all_families", []))
    n_dev_a = sp.get("attack_dev", 50_000)
    n_test_a = sp.get("attack_test", 200_000)
    fams = [f for f in np.unique(fam[a_idx])]
    dev_a, test_a = [], []
    total_a = len(a_idx)
    for f in fams:
        idx = a_idx[fam[a_idx] == f]
        half = len(idx) // 2
        d_pool, t_pool = idx[:half], idx[half:]
        if holdout_family is not None and f == holdout_family:
            test_a.append(t_pool if f in keep_all else _cap(t_pool, n_test_a, rng))
            continue  # never seen in dev (label-dependent steps)
        if f in keep_all:
            dev_a.append(d_pool); test_a.append(t_pool)
            continue
        share = len(idx) / total_a
        dev_a.append(_cap(d_pool, max(1, int(round(share * n_dev_a))), rng))
        if holdout_family is None:
            test_a.append(_cap(t_pool, max(1, int(round(share * n_test_a))), rng))
    dev_a = np.concatenate(dev_a) if dev_a else np.array([], int)
    test_a = np.concatenate(test_a) if test_a else np.array([], int)

    def mk(idx):
        idx = np.sort(idx)
        return Split(X[idx], y[idx], fam[idx])

    return DatasetSplits(
        name=cfg.get("name", "dataset"),
        train_benign=mk(tr_idx),
        dev=mk(np.concatenate([dv_b, dev_a])),
        test=mk(np.concatenate([te_b, test_a])),
        flag_vocabulary=vocab,
    )


def _cap(idx: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    if len(idx) <= n:
        return idx
    return np.sort(rng.choice(idx, n, replace=False))


def resample_prevalence(split: Split, pi: float, n: int, seed: int = 0) -> Split:
    """Draw a test subset with attack prevalence ``pi`` (for PR-AUC checks)."""
    rng = np.random.default_rng(seed)
    b = np.flatnonzero(split.y == 0); a = np.flatnonzero(split.y == 1)
    na = int(round(pi * n)); nb = n - na
    idx = np.concatenate([rng.choice(a, na, replace=na > len(a)),
                          rng.choice(b, nb, replace=nb > len(b))])
    return split.subset(np.sort(idx))


def synthetic_dataset(n_benign: int = 6000, n_attack: int = 20000, seed: int = 0,
                      families: Sequence[str] = ("DDoS", "DoS", "Reconnaissance", "Theft")) -> pd.DataFrame:
    """Synthetic NetFlow-like data for tests and smoke runs ONLY (not results)."""
    rng = np.random.default_rng(seed)
    rows = []
    def flow(kind):
        if kind == "benign":
            pin = rng.poisson(12); pout = rng.poisson(10)
            bpp = rng.lognormal(5.5, 0.4); dur = rng.lognormal(0.5, 0.8)
            flags = rng.choice([24, 27, 16, 18])
        elif kind in ("DDoS", "DoS"):
            pin = rng.poisson(1) + 1; pout = rng.poisson(200 if kind == "DDoS" else 120)
            bpp = rng.lognormal(4.0, 0.2); dur = rng.lognormal(-1.5, 0.5)
            flags = rng.choice([2, 4])
        elif kind == "Reconnaissance":
            pin = rng.poisson(1); pout = 1 + rng.poisson(1)
            bpp = rng.lognormal(4.1, 0.1); dur = rng.lognormal(-3, 0.5)
            flags = rng.choice([2, 20])
        else:  # low-and-slow theft
            pin = rng.poisson(14); pout = rng.poisson(13)
            bpp = rng.lognormal(5.9, 0.4); dur = rng.lognormal(1.2, 0.8)
            flags = rng.choice([24, 27])
        bin_ = pin * bpp * rng.uniform(0.8, 1.2); bout = pout * bpp * rng.uniform(0.8, 1.2)
        return pin, pout, bin_, bout, dur * 1000.0, flags
    t = 0.0
    weights = np.array([0.45, 0.4, 0.13, 0.02])[: len(families)]
    weights = weights / weights.sum()
    kinds = ["benign"] * n_benign + list(rng.choice(families, n_attack, p=weights))
    rng.shuffle(kinds)
    for k in kinds:
        t += rng.exponential(0.01)
        pin, pout, bin_, bout, dur_ms, flags = flow(k)
        rows.append(dict(IN_PKTS=pin, OUT_PKTS=pout, IN_BYTES=bin_, OUT_BYTES=bout,
                         FLOW_DURATION_MILLISECONDS=dur_ms, TCP_FLAGS=flags,
                         Label=int(k != "benign"), Attack=k if k != "benign" else "Benign",
                         FLOW_START=t))
    return pd.DataFrame(rows)
