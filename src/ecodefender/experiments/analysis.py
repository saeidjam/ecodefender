from __future__ import annotations

import os
from typing import Dict

import numpy as np
import pandas as pd

from .. import stats as st
from .common import out_dir, save_json

TARGET = "ecodefender_g"
FULL = "ecodefender_f"
LABEL_FREE_ORDER = ["ecodefender_f", "ecodefender_g", "ae_eif", "ae_if", "ae", "qae", "if"]


def detection_summary(m: pd.DataFrame) -> pd.DataFrame:
    cols = ["auroc", "pr_auc_pi", "tpr", "fpr", "prec_pi", "f1_pi"]
    g = m.groupby(["dataset", "detector"])[cols]
    out = g.mean().add_suffix("_mean").join(g.std().add_suffix("_sd")).reset_index()
    return out


def main(offline_dir: str = "results/offline", out: str = "results/analysis", primary: str = None,
         rope: float = 0.005, mcnemar_seed: int = 0) -> Dict:
    out_dir(out)
    m = pd.read_csv(os.path.join(offline_dir, "metrics.csv"))
    primary = primary or m["dataset"].iloc[0]
    res: Dict = {}

    detection_summary(m).to_csv(os.path.join(out, "detection_summary.csv"), index=False)

    # (i) omnibus over dataset x seed blocks
    lf = m[m["detector"].isin(LABEL_FREE_ORDER)]
    perf = lf.pivot_table(index=["dataset", "seed"], columns="detector", values="auroc")
    perf = perf[[c for c in LABEL_FREE_ORDER if c in perf.columns]].dropna()
    if perf.shape[0] >= 2 and perf.shape[1] >= 3:
        fr = st.friedman(perf)
        fr["cliques"] = st.nemenyi_cliques(fr["avg_ranks"], fr["cd"])
        fr["avg_ranks"] = fr["avg_ranks"].to_dict()
        save_json(fr, os.path.join(out, "friedman.json")); res["friedman"] = fr

    # (ii) pairwise on the primary dataset (seeds as replicates), and over all blocks
    for scope, sub in (("primary", lf[lf["dataset"] == primary]), ("all", lf)):
        p = sub.pivot_table(index=["dataset", "seed"], columns="detector", values="auroc").dropna()
        if TARGET in p.columns and p.shape[1] > 1:
            pw = st.pairwise_vs(p, TARGET)
            f = sub.pivot_table(index=["dataset", "seed"], columns="detector", values="fpr").dropna()
            pw["mean_dfpr_pp"] = [100 * (f[TARGET] - f[b]).mean() for b in pw["baseline"]]
            pw.insert(0, "scope", scope)
            pw.to_csv(os.path.join(out, f"pairwise_{scope}.csv"), index=False)
            if scope == "primary":
                d = (p[TARGET] - p[FULL]).to_numpy() if FULL in p.columns else None
                if d is not None and len(d) > 2:
                    res["equivalence"] = dict(tost=st.tost_paired(d, rope),
                                              bayes=st.bayesian_signed_rank(d, rope),
                                              rope=rope)
                    save_json(res["equivalence"], os.path.join(out, "equivalence.json"))
                    sd = float(np.std((p[TARGET] - p["ae_if"]).to_numpy(), ddof=1)) if "ae_if" in p else float(np.std(d, ddof=1))
                    save_json(dict(sd_paired=sd, n=len(d), mde=st.paired_mde(sd, len(d))), os.path.join(out, "power.json"))

    # (iii) McNemar on per-flow verdicts and (iv) Clopper-Pearson rates
    sdir = os.path.join(offline_dir, "scores")
    rows, ci_rows = [], []
    def load(det):
        path = os.path.join(sdir, f"{primary}_{det}_s{mcnemar_seed}.npz")
        return np.load(path) if os.path.exists(path) else None
    tgt = load(TARGET)
    if tgt is not None:
        y = tgt["y"].astype(bool)
        for b in [d for d in LABEL_FREE_ORDER if d != TARGET]:
            o = load(b)
            if o is None:
                continue
            for cls, mask in (("attack", y), ("benign", ~y)):
                r = st.mcnemar(tgt["pred"][mask], o["pred"][mask])
                rows.append(dict(baseline=b, flows=cls, n=int(mask.sum()), **r))
        for det in LABEL_FREE_ORDER + ["rf"]:
            o = load(det)
            if o is None:
                continue
            yy = o["y"].astype(bool); pr = o["pred"].astype(bool)
            fp, nb = int(pr[~yy].sum()), int((~yy).sum()); tp, na = int(pr[yy].sum()), int(yy.sum())
            ci_rows.append(dict(detector=det, fpr=fp / nb, fpr_lo=st.clopper_pearson(fp, nb)[0],
                                fpr_hi=st.clopper_pearson(fp, nb)[1], tpr=tp / na,
                                tpr_lo=st.clopper_pearson(tp, na)[0], tpr_hi=st.clopper_pearson(tp, na)[1],
                                n_benign=nb, n_attack=na))
    pd.DataFrame(rows).to_csv(os.path.join(out, "mcnemar.csv"), index=False)
    pd.DataFrame(ci_rows).to_csv(os.path.join(out, "fpr_intervals.csv"), index=False)

    # ablations, if present
    abl = m[m["detector"].str.startswith(("abl_", "loo_", "eco_"))]
    if len(abl):
        abl.groupby(["dataset", "detector"])[["auroc", "pr_auc_pi", "fpr"]].mean().reset_index() \
           .to_csv(os.path.join(out, "ablation.csv"), index=False)
    return res
