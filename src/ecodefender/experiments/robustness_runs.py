from __future__ import annotations

import copy
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..data import make_splits
from ..detector import build_detector
from ..metrics import detection_report
from ..robustness import (drift_stream, gaussian_noise, query_limited_evasion,
                          renormalise_label_free)
from .common import ae_config, out_dir, raw_dataset

DEFAULT_DETS = ["if", "ae_if", "ecodefender_g"]


def _fit(dn, splits, ae, seed, beta):
    return build_detector(dn, ae=ae, seed=seed, beta=beta).fit(splits.train_benign.X).calibrate(splits.dev.X, splits.dev.y)


def noise_and_evasion(cfg: Dict, data_root: str, dataset: str, out: str, detectors: Optional[List[str]] = None):
    rob = cfg.get("robustness", {})
    beta, pi = cfg.get("beta", 0.05), cfg.get("pi_operational", 0.10)
    ae = ae_config(cfg); dcfg = cfg["datasets"][dataset]
    df = raw_dataset(dataset, dcfg, data_root)
    rows = []
    for seed in cfg.get("seeds", list(range(10))):
        sp = make_splits(df, dcfg, seed=seed)
        sd = sp.train_benign.X.std(0)
        for dn in detectors or DEFAULT_DETS:
            det = _fit(dn, sp, ae, seed, beta)
            for lvl in rob.get("noise_levels", [0.0, 0.02, 0.05, 0.10]):
                Xn = gaussian_noise(sp.test.X, lvl, sd, seed=seed) if lvl > 0 else sp.test.X
                rep = detection_report(sp.test.y, det.score(Xn), det.predict(Xn), pi)
                rows.append(dict(seed=seed, detector=dn, scenario="noise", level=lvl, **rep))
            Xa = sp.test.X[sp.test.y == 1]
            rng = np.random.default_rng(seed)
            Xa = Xa[rng.choice(len(Xa), min(len(Xa), rob.get("evasion_flows", 5000)), replace=False)]
            for q in rob.get("query_budgets", [20, 50, 100]):
                r = query_limited_evasion(Xa, det.predict, det.score, queries=q,
                                          max_rel=rob.get("evasion_max_rel", 0.5), seed=seed)
                tpr_clean = float(det.predict(Xa).mean())
                rows.append(dict(seed=seed, detector=dn, scenario="evasion", level=q, asr=r.asr,
                                 n_initially_detected=r.n_initially_detected, n_evaded=r.n_evaded,
                                 tpr_clean=tpr_clean, tpr=tpr_clean * (1 - r.asr)))
            print(f"[robustness s{seed}] {dn} done")
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out_dir(out), f"robustness_{dataset}.csv"), index=False)
    return res


def drift(cfg: Dict, data_root: str, dataset: str, out: str, detectors: Optional[List[str]] = None):
    """P1 = the chronologically last ``drift_late_fraction`` of the dataset (a later capture period)."""
    rob = cfg.get("robustness", {})
    beta, pi = cfg.get("beta", 0.05), cfg.get("pi_operational", 0.10)
    ae = ae_config(cfg); dcfg = copy.deepcopy(cfg["datasets"][dataset])
    df = raw_dataset(dataset, dcfg, data_root)
    order = dcfg["mapping"].get("order")
    if order:
        df = df.sort_values(order, kind="mergesort").reset_index(drop=True)
    cut = int(len(df) * (1 - rob.get("drift_late_fraction", 0.2)))
    early, late = df.iloc[:cut], df.iloc[cut:]
    rows = []
    for seed in cfg.get("seeds", list(range(10))):
        sp0 = make_splits(early, dcfg, seed=seed)
        sp1 = make_splits(late, dcfg, seed=seed)
        for dn in detectors or DEFAULT_DETS:
            det = _fit(dn, sp0, ae, seed, beta)
            for mode in ("abrupt", "gradual"):
                for renorm in ((False, True) if mode == "abrupt" else (False,)):
                    d = copy.deepcopy(det)
                    for t, lam, X, y in drift_stream(sp0.test.X, sp0.test.y, sp1.test.X, sp1.test.y,
                                                     n_windows=rob.get("drift_windows", 20), seed=seed, mode=mode):
                        rep = detection_report(y, d.score(X), d.predict(X), pi)
                        rows.append(dict(seed=seed, detector=dn, mode=mode, renorm=renorm, window=t, lam=lam, **rep))
                        if renorm and hasattr(d, "norm_e"):
                            renormalise_label_free(d, X)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out_dir(out), f"drift_{dataset}.csv"), index=False)
    return res


def lofo(cfg: Dict, data_root: str, dataset: str, out: str, detectors: Optional[List[str]] = None):
    beta = cfg.get("beta", 0.05)
    ae = ae_config(cfg); dcfg = cfg["datasets"][dataset]
    df = raw_dataset(dataset, dcfg, data_root)
    fam_col = dcfg["mapping"]["family"]
    benign_vals = set(dcfg["mapping"].get("label_benign_values", [])) | {"Benign", "Normal", "benign", "normal", "BENIGN"}
    families = [f for f in df[fam_col].astype(str).unique() if f not in benign_vals]
    rows = []
    for seed in cfg.get("seeds", list(range(10))):
        for fam in families:
            sp = make_splits(df, dcfg, seed=seed, holdout_family=fam)
            for dn in detectors or ["ae_if", "ecodefender_g"]:
                det = _fit(dn, sp, ae, seed, beta)
                pred = det.predict(sp.test.X).astype(bool)
                y = sp.test.y.astype(bool)
                rows.append(dict(seed=seed, family=fam, detector=dn, tp=int(pred[y].sum()), n_attack=int(y.sum()),
                                 tpr=float(pred[y].mean()), fpr=float(pred[~y].mean())))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out_dir(out), f"lofo_{dataset}.csv"), index=False)
    return res


def transfer(cfg: Dict, data_root: str, out: str, detector: str = "ecodefender_g"):
    beta, pi = cfg.get("beta", 0.05), cfg.get("pi_operational", 0.10)
    ae = ae_config(cfg)
    names = list(cfg["datasets"])
    rows = []
    for seed in cfg.get("seeds", list(range(10))):
        sps = {n: make_splits(raw_dataset(n, cfg["datasets"][n], data_root), cfg["datasets"][n], seed=seed) for n in names}
        for src in names:
            det = _fit(detector, sps[src], ae, seed, beta)        # source-frozen parameters and thresholds
            for tgt in names:
                t = sps[tgt].test
                rep = detection_report(t.y, det.score(t.X), det.predict(t.X), pi)
                rows.append(dict(seed=seed, source=src, target=tgt, detector=detector, **rep))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out_dir(out), "transfer.csv"), index=False)
    return res
