from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def _cfg(a):
    from .experiments.common import experiment_config
    cfg = experiment_config(a.config)
    if getattr(a, "seeds", None):
        cfg["seeds"] = list(range(a.seeds))
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ecodefender", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, dataset=False):
        p.add_argument("--config", default="configs/experiment.yaml")
        p.add_argument("--data-root", default="data")
        p.add_argument("--out", default=None)
        p.add_argument("--seeds", type=int, default=None, help="override: use seeds 0..N-1")
        if dataset:
            p.add_argument("--dataset", required=True)

    common(sub.add_parser("offline")); common(sub.add_parser("ablation"))
    p = sub.add_parser("offline-select"); common(p); p.add_argument("--detectors", nargs="+", required=True)
    common(sub.add_parser("robustness"), True); common(sub.add_parser("drift"), True)
    common(sub.add_parser("lofo"), True); common(sub.add_parser("transfer"))
    p = sub.add_parser("export-test"); common(p, True); p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("analyze"); p.add_argument("--offline", default="results/offline")
    p.add_argument("--out", default="results/analysis"); p.add_argument("--primary", default=None)
    p.add_argument("--rope", type=float, default=0.005)
    p = sub.add_parser("profile"); p.add_argument("--model", required=True); p.add_argument("--flows", required=True)
    p.add_argument("--batch", type=int, default=64)
    p = sub.add_parser("energy"); p.add_argument("--runs", default="runs"); p.add_argument("--out", default="results/energy")
    p.add_argument("--reference", default="ae_if"); p.add_argument("--service-json", default=None)
    sub.add_parser("smoke")

    a = ap.parse_args(argv)

    if a.cmd in ("offline", "ablation", "offline-select"):
        from .experiments import offline
        offline.main(_cfg(a), a.data_root, a.out or ("results/ablation" if a.cmd == "ablation" else "results/offline"),
                     detectors=getattr(a, "detectors", None), ablations=a.cmd == "ablation")
    elif a.cmd == "robustness":
        from .experiments import robustness_runs as r
        r.noise_and_evasion(_cfg(a), a.data_root, a.dataset, a.out or "results/robustness")
    elif a.cmd == "drift":
        from .experiments import robustness_runs as r
        r.drift(_cfg(a), a.data_root, a.dataset, a.out or "results/robustness")
    elif a.cmd == "lofo":
        from .experiments import robustness_runs as r
        r.lofo(_cfg(a), a.data_root, a.dataset, a.out or "results/robustness")
    elif a.cmd == "transfer":
        from .experiments import robustness_runs as r
        r.transfer(_cfg(a), a.data_root, a.out or "results/robustness")
    elif a.cmd == "export-test":
        from .data import make_splits
        from .experiments.common import raw_dataset
        cfg = _cfg(a); d = cfg["datasets"][a.dataset]
        sp = make_splits(raw_dataset(a.dataset, d, a.data_root), d, seed=a.seed)
        np.savez_compressed(a.out or f"{a.dataset}_test.npz", X=sp.test.X, y=sp.test.y)
    elif a.cmd == "analyze":
        from .experiments import analysis
        analysis.main(a.offline, a.out, a.primary, a.rope)
    elif a.cmd == "profile":
        from .detector import HybridDetector
        det = HybridDetector.load(a.model); X = np.load(a.flows)["X"]
        print(json.dumps(det.profile_stages(X[:20000], batch=a.batch), indent=2))
    elif a.cmd == "energy":
        from .experiments import energy_analysis
        svc = json.load(open(a.service_json)) if a.service_json else None
        print(energy_analysis.main(a.runs, a.out, a.reference, svc).to_string(index=False))
    elif a.cmd == "smoke":
        from .smoke import run
        sys.exit(0 if run() else 1)


if __name__ == "__main__":
    main()
