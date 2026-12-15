# EcoDefender

**Decision-preserving gated autoencoder–isolation forest detection for energy-proportional intrusion detection on IoT edge gateways.**

This repository contains the full implementation of the paper:


**No data are included.** The datasets are public and must be downloaded from their owners (see [Datasets](#datasets)). Results, models and telemetry are written to `results/`, `runs/` and `figures/`, which git ignores.

---

## What is implemented

| Paper component | Module |
|---|---|
| 8-feature NetFlow schema, leakage guard | `features.py` |
| Chronological, leakage-free splits; LOFO | `data.py` |
| Composite flow transform Φ and its Lipschitz bound | `preprocessing.py` |
| Dense AE with local latent-compactness penalty (NumPy reference, analytical gradients) | `autoencoder.py` |
| Optional PyTorch trainer that exports the same artifact | `torch_backend.py` |
| Variance-weighted latent IF, standard IF, Extended IF (flat-array trees) | `isolation.py` |
| Quantile normalisation, convex fusion, FPR-budget calibration | `fusion.py` |
| **Uncertainty gate**: exact bounds (Prop. 1), recall monotonicity (Prop. 2), cost model (Prop. 3), Hoeffding / Clopper–Pearson overhead bounds (Prop. 4), calibration of *u* | `gate.py` |
| EcoDefender-F/-G, all baselines and every ablation behind one factory | `detector.py` |
| Prevalence-aware Prec/F1/PR-AUC | `metrics.py` |
| Friedman + Iman–Davenport, Nemenyi CD, Wilcoxon + Holm, rank-biserial, *d<sub>z</sub>*, McNemar, TOST, Bayesian signed-rank (ROPE), Welch ANOVA, cluster bootstrap, mixed model, power/MDE | `stats.py`, `stats/mixed_model.R` |
| Noise, query-limited evasion under problem-space constraints, drift, label-free re-normalisation | `robustness.py` |
| Energy integration, E<sub>inc</sub>/E<sub>dev</sub>, grid-intensity scenarios | `energy.py` |
| Gateway worker (micro-batching, gated inference, telemetry), flow replayer, power meters (INA219, CSV, simulated) | `runtime/` |
| Experiment drivers for RQ1–RQ3 and figure generation | `experiments/`, `scripts/make_figures.py` |

---

## Installation

```bash
git clone https://github.com/<your-account>/ecodefender.git
cd ecodefender
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,stats]"          # add ,torch for the PyTorch trainer
pytest -q                               # 29 tests, synthetic fixtures only
ecodefender smoke                       # synthetic end-to-end check
```

On a Raspberry Pi gateway, only the runtime is needed:

```bash
pip install -r requirements-pi.txt && pip install -e . --no-deps
```

Python ≥ 3.9. The inference path depends only on NumPy, so the same model artifact (`.npz`) runs on a workstation and on a Pi.

---

## Datasets

| Dataset | Source | Notes |
|---|---|---|
| BoT-IoT (primary) | NetFlow v2 version **NF-BoT-IoT-v2**: University of Queensland ML-based NIDS datasets (https://staff.itee.uq.edu.au/marius/NIDS_datasets/). Original: https://research.unsw.edu.au/projects/bot-iot-dataset | Ready to use with `configs/datasets/nf_bot_iot_v2.yaml` |
| Edge-IIoTset | IEEE DataPort, DOI 10.21227/mbc1-1h68, or Kaggle `mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot` | Convert the PCAPs to NetFlow (e.g. with nProbe, as for the UQ NetFlow datasets), or edit the column mapping |
| CICIoT2023 | https://www.unb.ca/cic/datasets/iotdataset-2023.html | Same as above: the official CSVs are not per-flow NetFlow records, so convert the PCAPs |

Expected layout (any CSV names; the glob is set in each dataset YAML):

```
data/
  bot_iot/        NF-BoT-IoT-v2.csv
  edge_iiotset/   *.csv
  ciciot2023/     *.csv
```

Each dataset YAML maps raw columns to the eight detector features (`pkts_total, bytes_total, duration, pkt_rate, pkts_in, pkts_out, bytes_per_pkt, flags`). Addresses, ports, timestamps and labels never reach the detector. Set `mapping.order` to a flow start-time column when your export has one, so that splits are chronological.

---

## Reproducing the paper

```bash
# RQ1 + gating fidelity: 3 datasets x 10 seeds x {IF, AE, QAE, AE-IF, AE-EIF, EcoDefender-F, EcoDefender-G, RF}
ecodefender offline   --config configs/experiment.yaml --data-root data
ecodefender ablation  --config configs/experiment.yaml --data-root data          # cumulative + leave-one-out

# Statistics: Friedman/Nemenyi, Wilcoxon+Holm, McNemar, TOST, Bayesian ROPE, Clopper-Pearson, power
ecodefender analyze   --offline results/offline --out results/analysis --primary bot_iot

# RQ3
ecodefender robustness --config configs/experiment.yaml --data-root data --dataset bot_iot
ecodefender drift      --config configs/experiment.yaml --data-root data --dataset bot_iot
ecodefender lofo       --config configs/experiment.yaml --data-root data --dataset bot_iot
ecodefender transfer   --config configs/experiment.yaml --data-root data

python scripts/make_figures.py --results results --out figures --dataset bot_iot
```

Or simply run `make all`. Every run writes per-flow scores, so all tests and figures can be regenerated without retraining.

### Gateway measurements (RQ2 cost and deployment)

See [`docs/testbed.md`](docs/testbed.md) for the full protocol. In short:

```bash
# workstation: export a deployable model and the replay flows
cp results/offline/models/bot_iot_ecodefender_g_s0.npz model.npz
ecodefender export-test --config configs/experiment.yaml --data-root data --dataset bot_iot --out test.npz

# each Raspberry Pi: detection worker (+ power logger, see docs)
python -m ecodefender.runtime.worker --model model.npz --port 9000 --telemetry telemetry.csv --cpu 1

# head node: constant-rate replay with a 50% attack mix
python -m ecodefender.runtime.replay --flows test.npz --rate 5000 --attack-mix 0.5 \
       --duration-s 3120 --gateways 10.0.0.11:9000 10.0.0.12:9000

# analysis: E_inc / E_dev with idle subtraction, cluster bootstrap, Welch ANOVA, mixed model, carbon
ecodefender energy --runs runs --out results/energy
Rscript stats/mixed_model.R results/energy/windows.csv ae_if     # lme4 version of the mixed model
ecodefender profile --model model.npz --flows test.npz            # per-stage service time
```

---

## Design notes

* **Gating is exact where it can be.** With *F = α ẽ + (1−α) s̃* and both scores clipped to [0,1], flows with *ẽ < ℓ = (τ−(1−α))/α* can never alarm and flows with *ẽ ≥ τ/α* always alarm. `UncertaintyGate.calibrate` picks the smallest relaxed bound *u* that keeps development FPR ≤ β and decision disagreement ≤ δ, and reports Hoeffding and Clopper–Pearson certificates for the FPR overhead. `tests/test_gate.py` checks Propositions 1–4 numerically.
* **The IF is traversed only for escalated flows** (`HybridDetector.decide`), which is where the energy saving comes from.
* **Normalisers are fitted on benign development flows** (`norm_fit="benign"`, configurable). This keeps the scale of ẽ and s̃ anchored to benign behaviour on attack-dominated benchmarks.
* **QAE** is emulated with INT8 weights, per-layer activation scales and int32 accumulation, so its accuracy can be measured anywhere. For latency measurements, deploy the same scales on an integer runtime.
* **The supervised Random Forest** is an upper reference that is *not* label-free. Its threshold uses out-of-fold scores to avoid calibrating on its own training data.

## Citation

See `CITATION.cff`.

## License

MIT (code only). The datasets are subject to their owners' licences.
