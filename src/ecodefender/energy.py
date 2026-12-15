from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd

GRID_SCENARIOS_G_PER_KWH = {
    # Quebec 2022 generation intensity (CER provincial profile, from ECCC NIR 1990-2022)
    "quebec": 1.2,
    # Global average 2024 (IEA Electricity Mid-Year Update 2025)
    "global": 445.0,
}


def window_energy(t_s: np.ndarray, p_w: np.ndarray, t0: float, t1: float) -> Dict[str, float]:
    """Trapezoidal energy (J) and mean power (W) of a power trace over [t0, t1]."""
    t_s = np.asarray(t_s, float); p_w = np.asarray(p_w, float)
    m = (t_s >= t0) & (t_s <= t1)
    t, p = t_s[m], p_w[m]
    if len(t) < 2:
        raise ValueError("fewer than two power samples in window")
    trap = getattr(np, "trapezoid", None) or np.trapz   # NumPy >= 2.0 / < 2.0
    e = float(trap(p, t))
    return dict(energy_j=e, mean_power_w=e / (t[-1] - t[0]), duration_s=float(t[-1] - t[0]), n_samples=int(len(t)))


@dataclass
class EnergyResult:
    p_active_w: float
    p_idle_w: float
    rate_fps: float
    e_inc_uj: float
    e_dev_mj: float

    @property
    def delta_p_w(self) -> float:
        return self.p_active_w - self.p_idle_w


def per_flow_energy(p_active_w: float, p_idle_w: float, completed: int, duration_s: float) -> EnergyResult:
    lam = completed / duration_s
    return EnergyResult(p_active_w, p_idle_w, lam,
                        e_inc_uj=1e6 * (p_active_w - p_idle_w) / lam,
                        e_dev_mj=1e3 * p_active_w / lam)


def co2e_g(energy_j, intensity_g_per_kwh: float):
    return np.asarray(energy_j, float) * intensity_g_per_kwh / 3.6e6


def gateway_year(p_w: float, intensity_g_per_kwh: float) -> Dict[str, float]:
    kwh = p_w * 8760.0 / 1000.0
    return dict(kwh=kwh, co2e_g=kwh * intensity_g_per_kwh)


def summarise_windows(df: pd.DataFrame) -> pd.DataFrame:
    """df columns: detector, gateway, window, p_active_w, p_idle_w, completed, duration_s."""
    out = df.copy()
    lam = out["completed"] / out["duration_s"]
    out["rate_fps"] = lam
    out["delta_p_w"] = out["p_active_w"] - out["p_idle_w"]
    out["e_inc_uJ"] = 1e6 * out["delta_p_w"] / lam
    out["e_dev_mJ"] = 1e3 * out["p_active_w"] / lam
    return out


def fit_power_vs_service_time(service_us: np.ndarray, delta_p_w: np.ndarray, rate_fps: float):
    """Delta P = a * t_s + b; returns slope, intercept, R^2 and W per busy core."""
    from scipy.stats import linregress
    r = linregress(service_us, delta_p_w)
    return dict(slope_w_per_us=float(r.slope), intercept_w=float(r.intercept), r2=float(r.rvalue ** 2),
                watts_per_busy_core=float(r.slope / (1e-6 * rate_fps)))
