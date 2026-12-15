from __future__ import annotations

import glob
import os
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .. import stats as st
from ..energy import (GRID_SCENARIOS_G_PER_KWH, fit_power_vs_service_time, gateway_year,
                      summarise_windows, window_energy)
from .common import out_dir, save_json


def collect_windows(runs_dir: str) -> pd.DataFrame:
    idle = {}
    for p in glob.glob(os.path.join(runs_dir, "idle", "*", "power.csv")):
        gw = os.path.basename(os.path.dirname(p))
        tr = pd.read_csv(p)
        idle[gw] = window_energy(tr.timestamp_s, tr.watts, tr.timestamp_s.min(), tr.timestamp_s.max())["mean_power_w"]
    rows = []
    for tel_path in glob.glob(os.path.join(runs_dir, "*", "*", "telemetry.csv")):
        gw_dir = os.path.dirname(tel_path); det = os.path.basename(os.path.dirname(gw_dir))
        gw = os.path.basename(gw_dir)
        if det == "idle":
            continue
        tel = pd.read_csv(tel_path); pw = pd.read_csv(os.path.join(gw_dir, "power.csv"))
        for _, w in tel.iterrows():
            e = window_energy(pw.timestamp_s, pw.watts, w.t_start, w.t_start + w.duration_s)
            rows.append(dict(detector=det, gateway=gw, window=int(w.window), p_active_w=e["mean_power_w"],
                             p_idle_w=idle.get(gw, np.nan), completed=int(w.completed), duration_s=w.duration_s,
                             p50_ms=w.p50_ms, p95_ms=w.p95_ms, p99_ms=w.p99_ms, cpu_util_pct=w.cpu_util_pct,
                             peak_rss_mb=w.peak_rss_mb, escalated=w.get("escalated", np.nan)))
    return summarise_windows(pd.DataFrame(rows))


def main(runs_dir: str = "runs", out: str = "results/energy", reference: str = "ae_if",
         service_us: Optional[Dict[str, float]] = None, load_fps: float = 5000.0) -> pd.DataFrame:
    out_dir(out)
    w = collect_windows(runs_dir)
    w.to_csv(os.path.join(out, "windows.csv"), index=False)

    rows = []
    for det, sub in w.groupby("detector"):
        est, ci = st.cluster_bootstrap(sub, "gateway", lambda d: d["e_inc_uJ"].mean())
        rows.append(dict(detector=det, e_inc_uJ=est, e_inc_lo=ci[0], e_inc_hi=ci[1],
                         e_dev_mJ=sub.e_dev_mJ.mean(), delta_p_w=sub.delta_p_w.mean(),
                         p50_ms=sub.p50_ms.mean(), p95_ms=sub.p95_ms.mean(),
                         peak_rss_mb=sub.peak_rss_mb.max(), cpu_util_pct=sub.cpu_util_pct.mean()))
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out, "cost_table.csv"), index=False)

    # Linear mixed model: e_inc ~ detector + (1 | gateway)  [+ window variance component]
    try:
        res, extra = st.mixed_model(w, f"e_inc_uJ ~ C(detector, Treatment('{reference}'))", "gateway",
                                    vc={"window": "0 + C(window)"})
        with open(os.path.join(out, "mixed_model.txt"), "w") as fh:
            fh.write(str(res.summary())); fh.write(f"\nICC(gateway) = {extra['icc_gateway']:.3f}\n")
    except ImportError as exc:
        print(f"[energy] mixed model skipped: {exc}  -> run stats/mixed_model.R on windows.csv")

    # Welch ANOVA across gateways, per detector
    welch = {}
    for det, sub in w.groupby("detector"):
        welch[det] = {m: st.welch_anova([g[m].to_numpy() for _, g in sub.groupby("gateway")])
                      for m in ("cpu_util_pct", "p95_ms", "delta_p_w") if sub.groupby("gateway").size().min() > 1}
    save_json(welch, os.path.join(out, "welch.json"))

    if service_us:
        t = table.set_index("detector")
        common = [d for d in service_us if d in t.index]
        save_json(fit_power_vs_service_time(np.array([service_us[d] for d in common]),
                                            t.loc[common, "delta_p_w"].to_numpy(), load_fps),
                  os.path.join(out, "power_vs_service.json"))

    carbon = []
    for _, r in table.iterrows():
        p_idle = float(w[w.detector == r.detector].p_idle_w.mean())
        for scen, I in GRID_SCENARIOS_G_PER_KWH.items():
            inc = gateway_year(r.delta_p_w, I); dev = gateway_year(p_idle + r.delta_p_w, I)
            carbon.append(dict(detector=r.detector, scenario=scen, intensity_g_per_kwh=I,
                               inc_kwh=inc["kwh"], inc_co2e_g=inc["co2e_g"], dev_kwh=dev["kwh"], dev_co2e_g=dev["co2e_g"]))
    pd.DataFrame(carbon).to_csv(os.path.join(out, "carbon.csv"), index=False)
    return table
