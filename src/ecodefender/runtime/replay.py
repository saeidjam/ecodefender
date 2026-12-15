"""Head-node flow replayer.

Streams held-out test flows to one or more gateways at a constant offered rate
with a fixed attack mix. Flow records are exported once with
``ecodefender export-test`` (``.npz`` with X, y) and never contain labels on
the wire: only ``flow_id,f1..f8`` is sent.

    python -m ecodefender.runtime.replay --flows test.npz --rate 5000 \
        --attack-mix 0.5 --duration-s 3720 --gateways 10.0.0.11:9000 10.0.0.12:9000
"""
from __future__ import annotations

import argparse
import socket
import threading
import time

import numpy as np


def build_stream(X: np.ndarray, y: np.ndarray, n: int, attack_mix: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    a = np.flatnonzero(y == 1); b = np.flatnonzero(y == 0)
    is_att = rng.random(n) < attack_mix
    idx = np.where(is_att, rng.choice(a, n), rng.choice(b, n))
    return idx


def replay_one(addr: str, X: np.ndarray, idx: np.ndarray, rate: float, chunk: int = 50):
    host, port = addr.rsplit(":", 1)
    sock = socket.create_connection((host, int(port)))
    period = chunk / rate
    t_next = time.perf_counter()
    try:
        for s in range(0, len(idx), chunk):
            rows = idx[s:s + chunk]
            payload = "".join(f"{s + k}," + ",".join(f"{v:.6g}" for v in X[i]) + "\n" for k, i in enumerate(rows))
            sock.sendall(payload.encode())
            t_next += period
            delay = t_next - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
    finally:
        sock.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flows", required=True); ap.add_argument("--rate", type=float, default=5000.0)
    ap.add_argument("--attack-mix", type=float, default=0.5); ap.add_argument("--duration-s", type=float, default=3720.0)
    ap.add_argument("--gateways", nargs="+", required=True); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    d = np.load(a.flows); X, y = d["X"], d["y"]
    n = int(a.rate * a.duration_s)
    threads = []
    for g, addr in enumerate(a.gateways):
        idx = build_stream(X, y, n, a.attack_mix, seed=a.seed + g)
        t = threading.Thread(target=replay_one, args=(addr, X, idx, a.rate)); t.start(); threads.append(t)
    for t in threads:
        t.join()


if __name__ == "__main__":
    main()
