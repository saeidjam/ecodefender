import numpy as np
import pandas as pd

from ecodefender.experiments import energy_analysis


def _trace(path, t0, t1, watts, rng):
    t = np.arange(t0, t1, 0.1)
    pd.DataFrame(dict(timestamp_s=t, watts=watts + rng.normal(0, 0.005, len(t)))).to_csv(path, index=False)


def test_energy_pipeline(tmp_path):
    rng = np.random.default_rng(0); runs = tmp_path / "runs"
    for gw in ("g1", "g2", "g3"):
        (runs / "idle" / gw).mkdir(parents=True)
        _trace(runs / "idle" / gw / "power.csv", 0, 300, 2.71, rng)
        for det, dp in (("ae_if", 0.33), ("ecodefender_g", 0.15)):
            d = runs / det / gw; d.mkdir(parents=True)
            _trace(d / "power.csv", 1000, 1000 + 3 * 600, 2.71 + dp, rng)
            pd.DataFrame([dict(window=k, t_start=1000 + 600 * k, duration_s=600, completed=5000 * 600,
                               p50_ms=2.9, p95_ms=6.5, p99_ms=9.0, cpu_util_pct=18.6, peak_rss_mb=104,
                               escalated=0) for k in range(3)]).to_csv(d / "telemetry.csv", index=False)
    table = energy_analysis.main(str(runs), str(tmp_path / "out")).set_index("detector")
    assert abs(table.loc["ecodefender_g", "e_inc_uJ"] - 30) < 1.0
    assert abs(table.loc["ae_if", "e_inc_uJ"] - 66) < 1.0
    c = pd.read_csv(tmp_path / "out" / "carbon.csv")
    assert set(c.scenario) == {"quebec", "global"}
