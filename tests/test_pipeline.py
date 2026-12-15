import socket
import threading
import time

import numpy as np

from ecodefender.autoencoder import AEConfig
from ecodefender.detector import HybridDetector, build_detector
from ecodefender.energy import per_flow_energy, window_energy
from ecodefender.robustness import gaussian_noise, query_limited_evasion, recompute_derived


def _fit(name, splits):
    return build_detector(name, ae=AEConfig(epochs=8)).fit(splits.train_benign.X).calibrate(splits.dev.X, splits.dev.y)


def test_all_detectors_run(splits):
    for n in ("if", "ae", "qae", "ae_if", "ae_eif", "ecodefender_f", "ecodefender_g", "rf"):
        d = _fit(n, splits)
        p = d.predict(splits.test.X); s = d.score(splits.test.X)
        assert p.shape == s.shape == splits.test.y.shape


def test_gated_recall_not_lower_than_full(splits):
    f = _fit("ecodefender_f", splits)
    g = build_detector("ecodefender_g", ae=AEConfig(epochs=8)).fit(splits.train_benign.X).calibrate(splits.dev.X, splits.dev.y)
    y = splits.test.y.astype(bool)
    # same seed and data -> identical models; gate may only add alarms
    assert np.all(g.predict(splits.test.X)[y] >= f.predict(splits.test.X)[y])


def test_save_load_and_profile(tmp_path, splits):
    g = _fit("ecodefender_g", splits); p = tmp_path / "m.npz"; g.save(str(p))
    h = HybridDetector.load(str(p))
    assert np.array_equal(g.decide(splits.test.X)[0], h.decide(splits.test.X)[0])
    prof = h.profile_stages(splits.test.X[:640], batch=64, repeats=1)
    assert set(prof) == {"phi", "encoder", "decoder_score", "iforest", "fusion", "gate"}


def test_robustness_consistency(splits):
    X = splits.test.X[:200]
    Xn = gaussian_noise(X, 0.1, splits.train_benign.X.std(0), seed=0)
    assert np.allclose(Xn, recompute_derived(Xn))
    d = _fit("ae_if", splits)
    Xa = splits.test.X[splits.test.y == 1][:300]
    r = query_limited_evasion(Xa, d.predict, d.score, queries=10, seed=0)
    assert 0 <= r.asr <= 1 and np.all(r.X_adv[:, 1] >= Xa[:, 1] - 1e-9)   # bytes never decrease


def test_energy_accounting():
    t = np.linspace(0, 600, 6001); p = 2.71 + 0.15 + 0 * t
    e = window_energy(t, p, 0, 600)
    assert np.isclose(e["mean_power_w"], 2.86)
    r = per_flow_energy(2.86, 2.71, 5000 * 600, 600)
    assert np.isclose(r.e_inc_uj, 30.0) and np.isclose(r.e_dev_mj, 0.572)


def test_worker_end_to_end_over_tcp(splits):
    from ecodefender.runtime.worker import DetectionWorker
    det = _fit("ecodefender_g", splits)
    w = DetectionWorker(det, max_batch=64, timeout_ms=2)
    with socket.socket() as s0:
        s0.bind(("127.0.0.1", 0)); port = s0.getsockname()[1]
    threading.Thread(target=w.serve, args=("127.0.0.1", port), daemon=True).start()
    threading.Thread(target=w.run, daemon=True).start()
    time.sleep(0.3)
    X = splits.test.X[:500]
    with socket.create_connection(("127.0.0.1", port)) as c:
        c.sendall("".join(f"{i}," + ",".join(map(str, x)) + "\n" for i, x in enumerate(X)).encode())
    t0 = time.time()
    while time.time() - t0 < 10:
        if w.window.summary()["completed"] >= 500:
            break
        time.sleep(0.1)
    s = w.roll_window(); w.stop()
    assert s["completed"] == 500 and s["p95_ms"] > 0
    assert s["exit_benign"] + s["escalated"] + s["exit_alarm"] == 500
