from __future__ import annotations

import os
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..data import make_splits
from ..detector import ABLATIONS, LABEL_FREE, HybridDetector, build_detector
from ..metrics import detection_report
from .common import ae_config, out_dir, raw_dataset


def _phi_z(det, X):
    Xp = det.phi.transform(X)
    return Xp, det.ae.encode(Xp)


def run_one(det_name: str, splits, ae, seed: int, beta: float, pi: float, backend: str = "numpy"):
    det = build_detector(det_name, ae=ae, seed=seed, beta=beta, backend=backend)
    t0 = time.time(); det.fit(splits.train_benign.X); t_fit = time.time() - t0
    det.calibrate(splits.dev.X, splits.dev.y)
    X, y = splits.test.X, splits.test.y
    t0 = time.time()
    route = None
    if isinstance(det, HybridDetector) and det.gate is not None:
        pred, route, score = det.decide(X)
    else:
        score = det.score(X); pred = det.predict(X)
    t_score = time.time() - t0
    rep = detection_report(y, score, pred, pi)
    rep.update(fit_s=t_fit, score_us_per_flow=1e6 * t_score / len(y))
    if route is not None:
        rep.update(rho=float((route == 1).mean()), rho_benign=float((route[y == 0] == 1).mean()),
                   rho_attack=float((route[y == 1] == 1).mean()))
    return det, rep, score, pred, route


def main(cfg: Dict, data_root: str, out: str = "results/offline", detectors: Optional[List[str]] = None,
         ablations: bool = False, save_scores: bool = True) -> pd.DataFrame:
    seeds = cfg.get("seeds", list(range(10)))
    beta, pi = cfg.get("beta", 0.05), cfg.get("pi_operational", 0.10)
    ae = ae_config(cfg)
    dets = detectors or (ABLATIONS if ablations else LABEL_FREE + ["rf"])
    out_dir(out); sdir = out_dir(out, "scores"); mdir = out_dir(out, "models")
    rows, alpha_rows, gate_rows = [], [], []
    for ds_name, dcfg in cfg["datasets"].items():
        df = raw_dataset(ds_name, dcfg, data_root)
        for seed in seeds:
            splits = make_splits(df, dcfg, seed=seed)
            for dn in dets:
                det, rep, score, pred, route = run_one(dn, splits, ae, seed, beta, pi, cfg.get("backend", "numpy"))
                name = getattr(det, "name", dn)
                rows.append(dict(dataset=ds_name, seed=seed, detector=dn, label=name, **rep))
                print(f"[{ds_name} s{seed}] {name:32s} AUROC={rep['auroc']:.4f} FPR={rep['fpr']:.4f} TPR={rep['tpr']:.4f}")
                if save_scores:
                    extra = {}
                    if isinstance(det, HybridDetector):
                        en = det.norm_e(det.ae.reconstruction_error(*_phi_z(det, splits.test.X)))
                        extra = dict(e_n=en.astype(np.float32),
                                     gate=np.array([det.alpha, det.tau] + ([det.gate.ell, det.gate.u] if det.gate else [])))
                    np.savez_compressed(os.path.join(sdir, f"{ds_name}_{dn}_s{seed}.npz"), **extra, score=score.astype(np.float32),
                                        pred=pred.astype(np.int8), y=splits.test.y.astype(np.int8),
                                        family=splits.test.family.astype(str),
                                        route=route if route is not None else np.array([], np.int8))
                if isinstance(det, HybridDetector):
                    for r in det.alpha_table_:
                        alpha_rows.append(dict(dataset=ds_name, seed=seed, detector=dn, **r))
                    if det.gate is not None:
                        for r in det.gate.calibration_:
                            gate_rows.append(dict(dataset=ds_name, seed=seed, **r))
                        det.save(os.path.join(mdir, f"{ds_name}_{dn}_s{seed}.npz"))
            pd.DataFrame(rows).to_csv(os.path.join(out, "metrics.csv"), index=False)
    pd.DataFrame(alpha_rows).to_csv(os.path.join(out, "alpha_tables.csv"), index=False)
    pd.DataFrame(gate_rows).to_csv(os.path.join(out, "gate_calibration.csv"), index=False)
    for ds_name, dcfg in cfg["datasets"].items():   # partition sizes (Table 'splits')
        s = make_splits(raw_dataset(ds_name, dcfg, data_root), dcfg, seed=seeds[0]).summary()
        s.insert(0, "dataset", ds_name)
        s.to_csv(os.path.join(out, f"splits_{ds_name}.csv"), index=False)
    return pd.DataFrame(rows)
