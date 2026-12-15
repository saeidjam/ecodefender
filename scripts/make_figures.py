import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
LS = [":", "--", "-.", (0, (3, 1, 1, 1)), (0, (5, 2)), "-", "-", (0, (1, 1))]
ORDER = ["if", "ae", "qae", "ae_if", "ae_eif", "ecodefender_f", "ecodefender_g"]
LABEL = {"if": "IF (raw)", "ae": "AE", "qae": "QAE (INT8)", "ae_if": "AE-IF (conv.)",
         "ae_eif": "AE-EIF (latent)", "ecodefender_f": "EcoDefender-F", "ecodefender_g": "EcoDefender-G"}
INK, AXIS = "#1f1f1f", "#c2c2c2"


def style():
    plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.grid": True, "grid.color": "#e7e7e7",
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "legend.fontsize": 6.5, "savefig.bbox": "tight", "pdf.fonttype": 42})


def skip(name, why):
    print(f"[skip] {name}: {why}")


def pooled(scores_dir, ds, det):
    files = sorted(glob.glob(os.path.join(scores_dir, f"{ds}_{det}_s*.npz")))
    if not files:
        return None
    ys, ss = [], []
    for f in files:
        d = np.load(f); ys.append(d["y"]); ss.append(d["score"])
    return np.concatenate(ys), np.concatenate(ss), np.load(files[0])


def fig_roc_pr(R, out, ds, pi=0.10):
    sd = os.path.join(R, "offline", "scores")
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.45)); any_ = False
    for i, det in enumerate(ORDER):
        p = pooled(sd, ds, det)
        if p is None:
            continue
        any_ = True; y, s, _ = p
        fpr, tpr, _ = roc_curve(y, s)
        lw = 1.6 if det.startswith("eco") else 1.0
        axs[0].plot(np.maximum(fpr, 1e-4), tpr, color=C[i], ls=LS[i], lw=lw, label=LABEL[det])
        prec = np.where(pi * tpr + (1 - pi) * fpr > 0, pi * tpr / (pi * tpr + (1 - pi) * fpr + 1e-15), 1)
        axs[1].plot(tpr, prec, color=C[i], ls=LS[i], lw=lw)
    if not any_:
        return skip("roc_pr", "no score files")
    axs[0].set_xscale("log"); axs[0].axvline(0.05, color=AXIS, ls="--", lw=0.8)
    axs[0].set_xlabel("False-positive rate (log)"); axs[0].set_ylabel("True-positive rate"); axs[0].legend(loc="lower right")
    axs[1].axhline(pi, color=AXIS, ls="--", lw=0.8); axs[1].set_xlabel("Recall"); axs[1].set_ylabel(f"Precision at π = {pi}")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig2_roc_pr.pdf")); plt.close(fig)


def fig_scores(R, out, ds):
    p = pooled(os.path.join(R, "offline", "scores"), ds, "ecodefender_g")
    if p is None or "e_n" not in p[2]:
        return skip("scores", "no EcoDefender-G scores")
    d = p[2]; y = d["y"].astype(bool); e = d["e_n"]; alpha, tau, ell, u = d["gate"][:4]
    fig, ax = plt.subplots(figsize=(3.45, 2.2)); bins = np.linspace(0, 1, 61)
    ax.hist(e[~y], bins, density=True, color=C[0], alpha=.55, label="Benign")
    ax.hist(e[y], bins, density=True, color=C[1], alpha=.55, label="Attack")
    ax.axvspan(max(ell, 0), u, color="#9e9e9e", alpha=.18, lw=0)
    if tau / alpha <= 1:
        ax.axvline(tau / alpha, color=INK, ls=":", lw=.9)
    ax.set_xlabel("Normalised stage-1 score"); ax.set_ylabel("Density"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig3_scores.pdf")); plt.close(fig)


def fig_gate(R, out, ds):
    p = os.path.join(R, "offline", "gate_calibration.csv")
    if not os.path.exists(p):
        return skip("gate", "gate_calibration.csv missing")
    g = pd.read_csv(p); g = g[g.dataset == ds].groupby("u").mean(numeric_only=True).reset_index()
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.2))
    axs[0].plot(g.u, 100 * g.rho, color=C[0], lw=1.6); axs[0].set_ylabel("ρ (% of flows)")
    axs[1].plot(g.u, 100 * (g.fpr_gated - g.fpr_full), color=C[1], ls="--", lw=1.6, label="ΔFPR")
    axs[1].plot(g.u, 100 * g.disagreement, color=C[2], lw=1.6, label="disagreement"); axs[1].legend()
    for a in axs:
        a.set_xlabel("Relaxed upper bound u")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig5_gate.pdf")); plt.close(fig)


def fig_pareto(R, out, ds):
    a = os.path.join(R, "analysis", "detection_summary.csv"); c = os.path.join(R, "energy", "cost_table.csv")
    if not (os.path.exists(a) and os.path.exists(c)):
        return skip("pareto", "detection_summary.csv or cost_table.csv missing")
    det = pd.read_csv(a); det = det[det.dataset == ds].set_index("detector"); cost = pd.read_csv(c).set_index("detector")
    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    for i, d in enumerate(ORDER):
        if d in det.index and d in cost.index:
            ax.scatter(cost.loc[d, "e_inc_uJ"], det.loc[d, "auroc_mean"], s=cost.loc[d, "peak_rss_mb"] * .6,
                       color=C[i], edgecolor="white", lw=1.2, zorder=3)
            ax.text(cost.loc[d, "e_inc_uJ"] + 1.5, det.loc[d, "auroc_mean"], LABEL[d], fontsize=6)
    ax.set_xlabel("Incremental energy per flow (µJ)"); ax.set_ylabel("AUROC")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig4_pareto.pdf")); plt.close(fig)


def fig_mix(R, out, ds):
    g = os.path.join(R, "offline", "gate_calibration.csv"); s = os.path.join(R, "stage_costs.json")
    c = os.path.join(R, "energy", "cost_table.csv")
    if not (os.path.exists(g) and os.path.exists(s)):
        return skip("mix", "gate_calibration.csv or stage_costs.json missing")
    cal = pd.read_csv(g); cal = cal[cal.dataset == ds]
    st = json.load(open(s))
    c1 = st["phi"] + st["encoder"] + st["decoder_score"]; c2 = st["iforest"]; cg = st.get("gate", 1.0)
    chosen = cal[cal.feasible].groupby("seed").first()
    rb, ra = chosen.rho_benign.mean(), chosen.rho_attack.mean()
    pi = np.linspace(0, 1, 101)
    fig, ax = plt.subplots(figsize=(3.45, 2.2))
    ax.plot(100 * pi, c1 + cg + ((1 - pi) * rb + pi * ra) * c2, color=C[6], lw=1.8, label="EcoDefender-G (model)")
    if os.path.exists(c):
        cost = pd.read_csv(c).set_index("detector")
        for i, d in enumerate(ORDER[:-1]):
            if d in cost.index:
                ax.axhline(cost.loc[d, "e_inc_uJ"], color=C[i], ls=LS[i], lw=1.0, label=LABEL[d])
    ax.set_xlabel("Attack prevalence π (%)"); ax.set_ylabel("Per-flow cost (µs ≈ µJ)"); ax.legend(fontsize=5.5)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig9_mix.pdf")); plt.close(fig)


def fig_load(R, out):
    p = os.path.join(R, "load_sweep.csv")
    if not os.path.exists(p):
        return skip("load", "load_sweep.csv missing")
    d = pd.read_csv(p)
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.1))
    axs[0].plot(d.offered_pct, d.completion_pct, marker="o", color=C[0]); axs[0].set_ylabel("Completion (%)")
    axs[1].plot(d.offered_pct, d.p95_ms, marker="s", color=C[1]); axs[1].set_yscale("log"); axs[1].set_ylabel("p95 (ms)")
    for a in axs:
        a.axvline(100, color=AXIS, ls="--"); a.set_xlabel("Offered load (% of C_ref)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig6_load.pdf")); plt.close(fig)


def fig_nodes(R, out, det="ecodefender_g"):
    p = os.path.join(R, "energy", "windows.csv")
    if not os.path.exists(p):
        return skip("nodes", "windows.csv missing")
    w = pd.read_csv(p); w = w[w.detector == det]
    gws = sorted(w.gateway.unique())
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.0))
    for a, col, lab in zip(axs, ["cpu_util_pct", "p95_ms", "delta_p_w"], ["CPU (%)", "p95 (ms)", "ΔP (W)"]):
        a.boxplot([w[w.gateway == g][col] for g in gws], widths=.55)
        a.set_xticks(range(1, len(gws) + 1)); a.set_xticklabels(gws, fontsize=5.5, rotation=90); a.set_ylabel(lab)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig7_nodes.pdf")); plt.close(fig)


def fig_robust(R, out, ds):
    p = os.path.join(R, "robustness", f"robustness_{ds}.csv"); t = os.path.join(R, "robustness", "transfer.csv")
    if not os.path.exists(p):
        return skip("robust", "robustness csv missing")
    r = pd.read_csv(p)
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.15))
    for i, det in enumerate(ORDER):
        n = r[(r.detector == det) & (r.scenario == "noise")].groupby("level").tpr.mean()
        e = r[(r.detector == det) & (r.scenario == "evasion")].groupby("level").asr.mean()
        if len(n):
            axs[0].plot(100 * n.index, 100 * n.values, marker="o", color=C[i], ls=LS[i], label=LABEL[det])
            axs[1].plot(e.index, 100 * e.values, marker="s", color=C[i], ls=LS[i])
    axs[0].set_xlabel("Noise (% of SD)"); axs[0].set_ylabel("TPR (%)"); axs[0].legend()
    axs[1].set_xlabel("Query budget"); axs[1].set_ylabel("ASR (%)")
    if os.path.exists(t):
        tr = pd.read_csv(t).pivot_table(index="source", columns="target", values="auroc")
        axs[2].imshow(tr.values, cmap="Blues", vmin=max(.5, tr.values.min() - .02), vmax=1); axs[2].grid(False)
        for i in range(tr.shape[0]):
            for j in range(tr.shape[1]):
                axs[2].text(j, i, f"{tr.values[i, j]:.3f}", ha="center", va="center", fontsize=6)
        axs[2].set_xticks(range(tr.shape[1])); axs[2].set_xticklabels(tr.columns, fontsize=6, rotation=30)
        axs[2].set_yticks(range(tr.shape[0])); axs[2].set_yticklabels(tr.index, fontsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig8_robust.pdf")); plt.close(fig)


def fig_cd(R, out):
    p = os.path.join(R, "analysis", "friedman.json")
    if not os.path.exists(p):
        return skip("cd", "friedman.json missing")
    fr = json.load(open(p)); ranks = fr["avg_ranks"]; cd = fr["cd"]; k = len(ranks)
    fig, ax = plt.subplots(figsize=(3.45, 1.8)); ax.axis("off")
    ax.plot([1, k], [.8, .8], color=INK, lw=.8)
    for r in range(1, k + 1):
        ax.plot([r, r], [.8, .84], color=INK, lw=.8); ax.text(r, .87, str(r), ha="center", fontsize=6.5)
    ax.plot([1, 1 + cd], [.97, .97], color=INK, lw=1.4); ax.text(1 + cd / 2, .99, f"CD = {cd:.2f}", ha="center", fontsize=6.5)
    items = sorted(ranks.items(), key=lambda kv: kv[1]); half = (k + 1) // 2
    for j, (n, r) in enumerate(items[:half]):
        y = .62 - .13 * j; ax.plot([r, r, .9], [.8, y, y], color=INK, lw=.7)
        ax.text(.85, y, f"{LABEL.get(n, n)} ({r:.2f})", ha="right", va="center", fontsize=6)
    for j, (n, r) in enumerate(items[half:][::-1]):
        y = .62 - .13 * j; ax.plot([r, r, k + .1], [.8, y, y], color=INK, lw=.7)
        ax.text(k + .15, y, f"({r:.2f}) {LABEL.get(n, n)}", ha="left", va="center", fontsize=6)
    for j, grp in enumerate(fr.get("cliques", [])):
        rs = [ranks[g] for g in grp]; ax.plot([min(rs) - .05, max(rs) + .05], [.74 - .03 * j] * 2, color=C[0], lw=2.2)
    ax.set_xlim(-1.6, k + 2.6); fig.savefig(os.path.join(out, "fig10_cd.pdf")); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures"); ap.add_argument("--dataset", default="bot_iot")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); style()
    fig_roc_pr(a.results, a.out, a.dataset); fig_scores(a.results, a.out, a.dataset)
    fig_gate(a.results, a.out, a.dataset); fig_pareto(a.results, a.out, a.dataset)
    fig_mix(a.results, a.out, a.dataset); fig_load(a.results, a.out); fig_nodes(a.results, a.out)
    fig_robust(a.results, a.out, a.dataset); fig_cd(a.results, a.out)


if __name__ == "__main__":
    main()
