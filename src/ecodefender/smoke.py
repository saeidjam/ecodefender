from __future__ import annotations

import os
import tempfile

import numpy as np

from .autoencoder import AEConfig
from .data import make_splits, synthetic_dataset
from .detector import HybridDetector, build_detector
from .metrics import detection_report

SYNTH_CFG = {
    "name": "synthetic",
    "mapping": dict(pkts_in="IN_PKTS", pkts_out="OUT_PKTS", bytes_in="IN_BYTES", bytes_out="OUT_BYTES",
                    duration="FLOW_DURATION_MILLISECONDS", duration_scale=1e-3, flags="TCP_FLAGS",
                    label="Label", family="Attack", order="FLOW_START"),
    "splits": {"attack_dev": 3000, "attack_test": 8000, "keep_all_families": ["Theft"]},
}


def run(verbose: bool = True) -> bool:
    df = synthetic_dataset(4000, 12000, seed=7)
    sp = make_splits(df, SYNTH_CFG, seed=0)
    ok = True
    for name in ("ae_if", "ecodefender_f", "ecodefender_g"):
        det = build_detector(name, ae=AEConfig(epochs=10)).fit(sp.train_benign.X).calibrate(sp.dev.X, sp.dev.y)
        rep = detection_report(sp.test.y, det.score(sp.test.X), det.predict(sp.test.X))
        ok &= rep["auroc"] > 0.8
        if verbose:
            print(f"{det.name:16s} AUROC={rep['auroc']:.3f} TPR={rep['tpr']:.3f} FPR={rep['fpr']:.3f}")
        if name == "ecodefender_g":
            with tempfile.TemporaryDirectory() as td:
                p = os.path.join(td, "m.npz"); det.save(p); det2 = HybridDetector.load(p)
                same = np.array_equal(det.decide(sp.test.X)[0], det2.decide(sp.test.X)[0])
                ok &= same
                if verbose:
                    print("save/load round-trip identical:", same)
    if verbose:
        print("SMOKE", "PASSED" if ok else "FAILED")
    return bool(ok)
