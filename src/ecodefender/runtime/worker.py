"""Gateway detection worker.

Receives flow records over TCP (one CSV line per flow: ``flow_id,f1,...,f8``),
micro-batches them (``max_batch`` flows or ``timeout_ms``), scores them with a
frozen detector artifact (``.npz``), and writes one telemetry row per window.
Decision latency is measured on the gateway's monotonic clock from the moment
a record is read to the moment its verdict is produced, so no cross-host
clock synchronisation is required.

Run on each Raspberry Pi:
    python -m ecodefender.runtime.worker --model model.npz --port 9000 \
        --telemetry tel.csv --window-s 600 --cpu 1
"""
from __future__ import annotations

import argparse
import csv
import os
import queue
import socket
import threading
import time
from typing import Optional

import numpy as np

from ..detector import HybridDetector
from .telemetry import WindowTelemetry


class DetectionWorker:
    def __init__(self, detector: HybridDetector, max_batch: int = 64, timeout_ms: float = 2.0,
                 gated: bool = True, alert_log: Optional[str] = None):
        self.det, self.max_batch, self.timeout = detector, max_batch, timeout_ms / 1000.0
        self.gated = gated and detector.gate is not None
        self.q: "queue.Queue" = queue.Queue(maxsize=200_000)
        self.window = WindowTelemetry()
        self.lock = threading.Lock()
        self.alert_fh = open(alert_log, "a") if alert_log else None
        self._stop = threading.Event()

    # ---------------------------------------------------------- ingestion
    def ingest_line(self, line: str) -> bool:
        parts = line.strip().split(",")
        if len(parts) < 9:
            return False
        try:
            self.q.put_nowait((time.perf_counter(), parts[0], np.array(parts[1:9], dtype=np.float64)))
            return True
        except queue.Full:
            return False   # counted as not completed (overload)

    def serve(self, host: str, port: int):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((host, port)); srv.listen(8); srv.settimeout(0.5)

        def handle(conn):
            with conn, conn.makefile("r") as fh:
                for line in fh:
                    if self._stop.is_set():
                        break
                    self.ingest_line(line)

        while not self._stop.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            threading.Thread(target=handle, args=(conn,), daemon=True).start()
        srv.close()

    # ---------------------------------------------------------- detection
    def _next_batch(self):
        items = []
        try:
            items.append(self.q.get(timeout=0.05))
        except queue.Empty:
            return items
        deadline = time.perf_counter() + self.timeout
        while len(items) < self.max_batch:
            rem = deadline - time.perf_counter()
            if rem <= 0:
                break
            try:
                items.append(self.q.get(timeout=rem))
            except queue.Empty:
                break
        return items

    def process_batch(self, items):
        t_in = np.array([i[0] for i in items]); ids = [i[1] for i in items]
        X = np.stack([i[2] for i in items])
        if self.gated:
            dec, routes, _ = self.det.decide(X)
        else:
            dec, routes = self.det.predict(X), None
        t_out = time.perf_counter()
        with self.lock:
            self.window.add(1000.0 * (t_out - t_in), dec, routes)
        if self.alert_fh is not None:
            for fid, d in zip(ids, dec):
                if d:
                    self.alert_fh.write(f"{time.time():.6f},{fid}\n")
        return dec

    def run(self):
        while not self._stop.is_set():
            items = self._next_batch()
            if items:
                self.process_batch(items)

    def roll_window(self):
        with self.lock:
            s = self.window.summary(); self.window = WindowTelemetry()
        s["queue_len"] = self.q.qsize()
        return s

    def stop(self):
        self._stop.set()
        if self.alert_fh:
            self.alert_fh.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True); ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=9000); ap.add_argument("--telemetry", default="telemetry.csv")
    ap.add_argument("--window-s", type=float, default=600.0); ap.add_argument("--warmup-s", type=float, default=120.0)
    ap.add_argument("--windows", type=int, default=5); ap.add_argument("--max-batch", type=int, default=64)
    ap.add_argument("--timeout-ms", type=float, default=2.0); ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--cpu", type=int, default=None, help="pin the detection thread's process to this core")
    ap.add_argument("--alert-log", default=None)
    a = ap.parse_args(argv)
    if a.cpu is not None and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {a.cpu})
    det = HybridDetector.load(a.model)
    w = DetectionWorker(det, a.max_batch, a.timeout_ms, gated=not a.no_gate, alert_log=a.alert_log)
    threading.Thread(target=w.serve, args=(a.host, a.port), daemon=True).start()
    threading.Thread(target=w.run, daemon=True).start()
    time.sleep(a.warmup_s); w.roll_window()
    with open(a.telemetry, "w", newline="") as fh:
        writer = None
        for k in range(a.windows):
            time.sleep(a.window_s)
            row = dict(window=k, **w.roll_window())
            if writer is None:
                writer = csv.DictWriter(fh, fieldnames=list(row)); writer.writeheader()
            writer.writerow(row); fh.flush(); print(row)
    w.stop()


if __name__ == "__main__":
    main()
