"""Power-meter adapters for on-gateway energy measurement.

All meters expose ``read() -> (timestamp_s, watts)`` and are polled by
``PowerLogger`` at a fixed rate into a CSV that ``energy.window_energy``
integrates. Use an *external* meter at the USB-C input (the boundary used in
the paper). Adapters:

* ``INA219Meter``   — INA219/INA226 shunt monitor on I2C (``pip install smbus2``)
* ``CsvTailMeter``  — any USB meter whose vendor tool appends "ts,watts" lines
* ``SimulatedMeter``— deterministic synthetic trace for tests only
"""
from __future__ import annotations

import csv
import threading
import time
from typing import Optional, Tuple


class PowerMeter:
    def read(self) -> Tuple[float, float]:  # pragma: no cover - interface
        raise NotImplementedError


class INA219Meter(PowerMeter):
    """INA219 at ``address`` on I2C ``bus``; ``shunt_ohm`` must match the board."""

    REG_BUS, REG_SHUNT = 0x02, 0x01

    def __init__(self, bus: int = 1, address: int = 0x40, shunt_ohm: float = 0.1):
        from smbus2 import SMBus  # optional dependency
        self.bus, self.addr, self.r = SMBus(bus), address, shunt_ohm

    def _word(self, reg: int) -> int:
        v = self.bus.read_word_data(self.addr, reg)
        return ((v & 0xFF) << 8) | (v >> 8)

    def read(self):
        raw_bus = self._word(self.REG_BUS)
        v_bus = (raw_bus >> 3) * 0.004                 # 4 mV LSB
        raw_sh = self._word(self.REG_SHUNT)
        if raw_sh & 0x8000:
            raw_sh -= 1 << 16
        v_sh = raw_sh * 10e-6                           # 10 uV LSB
        return time.time(), v_bus * (v_sh / self.r)


class CsvTailMeter(PowerMeter):
    """Reads the last line of a CSV ("timestamp_s,watts") written by a vendor tool."""

    def __init__(self, path: str):
        self.path = path

    def read(self):
        with open(self.path, "rb") as fh:
            fh.seek(0, 2); size = fh.tell(); fh.seek(max(0, size - 256))
            last = fh.read().decode().strip().splitlines()[-1]
        ts, w = last.split(",")[:2]
        return float(ts), float(w)


class SimulatedMeter(PowerMeter):
    """Idle power plus a load-proportional term; for tests and dry runs only."""

    def __init__(self, idle_w: float = 2.7, load_fn=None):
        self.idle_w, self.load_fn = idle_w, load_fn or (lambda: 0.0)

    def read(self):
        return time.time(), self.idle_w + float(self.load_fn())


class PowerLogger:
    """Poll a meter at ``hz`` in a background thread and append to CSV."""

    def __init__(self, meter: PowerMeter, path: str, hz: float = 10.0):
        self.meter, self.path, self.period = meter, path, 1.0 / hz
        self._stop = threading.Event(); self._t: Optional[threading.Thread] = None

    def _run(self):
        with open(self.path, "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["timestamp_s", "watts"])
            nxt = time.time()
            while not self._stop.is_set():
                ts, p = self.meter.read(); w.writerow([f"{ts:.6f}", f"{p:.5f}"]); fh.flush()
                nxt += self.period
                time.sleep(max(0.0, nxt - time.time()))

    def start(self):
        self._t = threading.Thread(target=self._run, daemon=True); self._t.start(); return self

    def stop(self):
        self._stop.set()
        if self._t:
            self._t.join(timeout=2)
