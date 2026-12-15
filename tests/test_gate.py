"""Propositions 1-4 of the paper, checked numerically on random scores."""
import numpy as np
import pytest

from ecodefender.gate import (EXIT_ALARM, EXIT_BENIGN, UncertaintyGate, exact_bounds,
                              expected_cost, hoeffding_overhead_bound)


@pytest.mark.parametrize("alpha,tau", [(0.6, 0.55), (0.8, 0.5), (0.5, 0.7)])
def test_exactness_prop1(alpha, tau):
    rng = np.random.default_rng(0)
    e, s = rng.random(200_000), rng.random(200_000)
    F = alpha * e + (1 - alpha) * s
    ell, up = exact_bounds(alpha, tau)
    assert not np.any(F[e < ell] >= tau)          # benign exit never misses an alarm
    assert np.all(F[e >= up] >= tau)              # exact upper exit always alarms
    g = UncertaintyGate(alpha, tau)               # u defaults to exact bound
    dec, _, _ = g.decide(e, lambda m: s[m])
    assert np.array_equal(dec.astype(bool), F >= tau)


def test_recall_monotonicity_prop2():
    rng = np.random.default_rng(1)
    e, s = rng.random(100_000), rng.random(100_000)
    alpha, tau = 0.6, 0.55
    full = alpha * e + (1 - alpha) * s >= tau
    for u in np.linspace(0.3, tau / alpha, 12):
        g = UncertaintyGate(alpha, tau, u=float(u))
        dec, r, _ = g.decide(e, lambda m: s[m])
        assert np.all(dec.astype(bool) >= full)   # pointwise G >= F
        # overhead bounded by P(e >= u)
        assert (dec.astype(bool) & ~full).mean() <= (e >= u).mean() + 1e-12


def test_stage2_only_on_escalated():
    e = np.array([0.0, 0.3, 0.9, 0.5]); calls = {}
    g = UncertaintyGate(0.6, 0.55, u=0.7)
    def s_fn(mask):
        calls["n"] = int(mask.sum()); return np.full(mask.sum(), 0.5)
    _, r, _ = g.decide(e, s_fn)
    assert calls["n"] == int((r == 1).sum())
    assert r[0] == EXIT_BENIGN and r[2] == EXIT_ALARM


def test_energy_proportionality_prop3():
    pi = np.linspace(0, 1, 11)
    c = expected_cost(0.24, 0.09, pi, 3, 19, 41, 1)
    assert np.all(np.diff(c) < 0) and np.isclose(c[0] - c[-1], (0.24 - 0.09) * 41)


def test_hoeffding_prop4_coverage():
    rng = np.random.default_rng(2); p_true = 0.01; n = 2000; viol = 0
    for _ in range(400):
        k = rng.binomial(n, p_true)
        viol += p_true > hoeffding_overhead_bound(k, n, grid_size=48, gamma=0.05)
    assert viol / 400 <= 0.05


def test_calibration_respects_constraints():
    rng = np.random.default_rng(3); n = 20000
    y = rng.random(n) < 0.5
    e = np.where(y, rng.beta(7, 2.6, n), rng.beta(2, 9, n)); s = np.clip(0.5 * e + 0.5 * rng.random(n), 0, 1)
    g = UncertaintyGate(0.6, 0.55).calibrate(e, s, y, beta=0.05, delta=0.005)
    row = next(r for r in g.calibration_ if r["u"] == g.u)
    assert row["disagreement"] <= 0.005 and row["fpr_gated"] <= 0.05
    assert row["tpr_gated"] >= row["tpr_full"]
