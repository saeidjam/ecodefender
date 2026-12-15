# Gateway testbed protocol

This document describes the measurement protocol behind the RQ2 cost and deployment results.

## Hardware and OS

* 10 × Raspberry Pi 4 Model B (4 GB), with identical OS images (Raspberry Pi OS Lite 64-bit) and no desktop, HDMI, Wi-Fi or Bluetooth.
* Head node and gateways on an isolated VLAN behind a managed Gigabit switch.
* CPU governor fixed for reproducibility: `echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor`.
* Record `uname -a`, `vcgencmd version`, the Python and NumPy versions, and the ambient temperature. Watch for thermal throttling with `vcgencmd get_throttled`, and reject any window in which the board throttled.

## Power measurement boundary

* Measure at the **USB-C input** of each gateway with an external meter, either an INA219/INA226 breakout in series with the supply (`INA219Meter`) or a logging USB meter (`CsvTailMeter`). Sample at ≥ 10 Hz.
* Run `PowerLogger` on a *different* host if possible. If it runs on the gateway, it executes in both the idle and the active runs, so its cost cancels in ΔP.

```python
from ecodefender.runtime.power_meter import INA219Meter, PowerLogger
PowerLogger(INA219Meter(bus=1, address=0x40, shunt_ohm=0.1), "power.csv", hz=10).start()
```

## Procedure per detector × gateway

1. **Idle baseline.** Run the ingestion path with detection disabled for 10 min while logging power to `runs/idle/<gateway>/power.csv`.
2. **Active run.** Start `ecodefender.runtime.worker` with `--warmup-s 120 --window-s 600 --windows 5` and start the replayer at the target offered load (5,000 flows/s, 50 % attack mix). Store `telemetry.csv` and `power.csv` under `runs/<detector>/<gateway>/`.
3. **Order effects.** Randomise the order of detectors per gateway and keep at least 5 min of cool-down between runs.

`ecodefender energy --runs runs` then computes, per window:

* `E_inc = (P_active − P_idle) / λ`, the detector's share (µJ/flow);
* `E_dev = P_active / λ`, the whole device (mJ/flow);

and, across windows and gateways:

* a gateway-level cluster bootstrap for intervals;
* Welch ANOVA across gateways;
* a mixed model with random intercepts for gateway and window;
* the carbon table for the Québec and global grid scenarios.

## Stage profile

```bash
ecodefender profile --model model.npz --flows test.npz > results/stage_costs.json
```

Run this on the gateway with the detection core pinned. The profile gives the per-stage service time that orders the cascade and feeds `fig9_mix.pdf`.

## Load sweep and capacity

Repeat the active run at 25, 50, 75, 90, 100, 110 and 120 % of a provisional capacity. Write `results/load_sweep.csv` with the columns `offered_pct, completion_pct, p95_ms`. Define `C_ref` as the highest rate with ≥ 99 % completion and p95 ≤ 15 ms, then re-express the levels relative to it.

## Physical scaling

Run 1, 2, 5 and 10 gateways at 90 % of `C_ref` each and report the aggregate completed flows/s and the per-gateway efficiency. Do not extrapolate beyond the physical testbed.
