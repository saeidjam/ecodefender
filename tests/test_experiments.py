"""End-to-end experiment drivers on synthetic CSVs (no real data)."""
import json
import os
import subprocess
import sys

import yaml

from ecodefender.data import synthetic_dataset


def test_offline_analysis_figures(tmp_path):
    data = tmp_path / "data" / "synth"; data.mkdir(parents=True)
    synthetic_dataset(2500, 8000, seed=11).to_csv(data / "flows.csv", index=False)
    cfgdir = tmp_path / "configs"; (cfgdir / "datasets").mkdir(parents=True)
    ds = dict(name="synth", subdir="synth", files="*.csv",
              mapping=dict(pkts_in="IN_PKTS", pkts_out="OUT_PKTS", bytes_in="IN_BYTES", bytes_out="OUT_BYTES",
                           duration="FLOW_DURATION_MILLISECONDS", duration_scale=0.001, flags="TCP_FLAGS",
                           label="Label", family="Attack", order="FLOW_START"),
              splits=dict(attack_dev=2000, attack_test=5000, keep_all_families=["Theft"]))
    yaml.safe_dump(ds, open(cfgdir / "datasets" / "synth.yaml", "w"))
    exp = dict(seeds=[0, 1, 2], beta=0.05, pi_operational=0.1, datasets={"synth": "datasets/synth.yaml"},
               autoencoder=dict(epochs=6), robustness=dict(noise_levels=[0, 0.05], query_budgets=[5],
                                                           evasion_flows=200, drift_windows=4))
    yaml.safe_dump(exp, open(cfgdir / "experiment.yaml", "w"))
    env = dict(os.environ, PYTHONPATH=os.path.join(os.path.dirname(__file__), "..", "src"), MPLBACKEND="Agg")
    run = lambda *a: subprocess.run([sys.executable, "-m", "ecodefender.cli", *a], cwd=tmp_path, env=env,
                                    check=True, capture_output=True, text=True)
    run("offline-select", "--config", "configs/experiment.yaml", "--data-root", "data",
        "--detectors", "if", "ae_if", "ecodefender_f", "ecodefender_g")
    run("analyze", "--offline", "results/offline", "--out", "results/analysis", "--primary", "synth")
    fr = json.load(open(tmp_path / "results/analysis/friedman.json"))
    assert fr["k"] == 4 and fr["N"] == 3
    assert (tmp_path / "results/analysis/mcnemar.csv").exists()
    assert (tmp_path / "results/analysis/equivalence.json").exists()
    run("robustness", "--config", "configs/experiment.yaml", "--data-root", "data", "--dataset", "synth", "--seeds", "1")
    run("lofo", "--config", "configs/experiment.yaml", "--data-root", "data", "--dataset", "synth", "--seeds", "1")
    run("drift", "--config", "configs/experiment.yaml", "--data-root", "data", "--dataset", "synth", "--seeds", "1")
    subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "..", "scripts", "make_figures.py"),
                    "--results", "results", "--out", "figures", "--dataset", "synth"],
                   cwd=tmp_path, env=env, check=True, capture_output=True, text=True)
    figs = set(os.listdir(tmp_path / "figures"))
    assert {"fig2_roc_pr.pdf", "fig3_scores.pdf", "fig5_gate.pdf", "fig8_robust.pdf", "fig10_cd.pdf"} <= figs
