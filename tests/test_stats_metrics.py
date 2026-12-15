import numpy as np
import pandas as pd
from scipy import stats as sps

from ecodefender import stats as st
from ecodefender.fusion import calibrate_threshold
from ecodefender.metrics import f1_at_prevalence, pr_auc_at_prevalence, prec_at_prevalence


def test_prevalence_precision_formula():
    assert np.isclose(prec_at_prevalence(0.921, 0.028, 0.1), 0.0921 / (0.0921 + 0.0252))
    assert 0 < f1_at_prevalence(0.9, 0.03, 0.1) < 1


def test_pr_auc_prevalence_matches_resampling():
    rng = np.random.default_rng(0); n = 40000
    y = rng.random(n) < 0.5; s = np.where(y, rng.normal(2, 1, n), rng.normal(0, 1, n))
    from sklearn.metrics import average_precision_score
    a = np.flatnonzero(y); b = np.flatnonzero(~y)
    idx = np.concatenate([a[:2000], b[:18000]])                      # pi = 0.1
    ap = average_precision_score(y[idx], s[idx])
    assert abs(pr_auc_at_prevalence(y, s, 0.1) - ap) < 0.03


def test_threshold_calibration_fpr_budget():
    rng = np.random.default_rng(1); y = rng.random(10000) < 0.5; s = rng.normal(y * 2.0, 1.0)
    tau, tpr, fpr = calibrate_threshold(s, y, 0.05)
    assert fpr <= 0.05 and fpr > 0.04


def test_friedman_cd_and_holm():
    rng = np.random.default_rng(2)
    perf = pd.DataFrame({"a": 0.95 + rng.normal(0, .003, 30), "b": 0.94 + rng.normal(0, .003, 30),
                         "c": 0.90 + rng.normal(0, .003, 30)})
    fr = st.friedman(perf)
    assert fr["p_chi2"] < 1e-6 and list(fr["avg_ranks"].index) == ["a", "b", "c"]
    assert np.isclose(st.nemenyi_cd(7, 30), 1.6445, atol=1e-3)
    assert np.allclose(st.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    x = sps.chi2.sf(fr["chi2"], 2); assert np.isclose(x, fr["p_chi2"])


def test_pairwise_effect_sizes():
    perf = pd.DataFrame({"t": np.linspace(.97, .98, 10), "b": np.linspace(.95, .96, 10)})
    pw = st.pairwise_vs(perf, "t")
    assert pw.loc[0, "wins"] == 10 and pw.loc[0, "rank_biserial"] == 1.0 and pw.loc[0, "p"] < 0.01


def test_mcnemar_and_cp():
    a = np.array([1] * 30 + [0] * 10 + [1] * 50); b = np.array([0] * 30 + [1] * 10 + [1] * 50)
    r = st.mcnemar(a, b); assert r["b"] == 30 and r["c"] == 10 and r["p"] < 0.01
    lo, hi = st.clopper_pearson(53, 1908); assert np.isclose(lo, 0.02088, atol=1e-4) and np.isclose(hi, 0.03618, atol=1e-4)


def test_equivalence_tests():
    rng = np.random.default_rng(3); d = rng.normal(-0.002, 0.0015, 10)
    assert st.tost_paired(d, 0.005)["equivalent"]
    b = st.bayesian_signed_rank(d, 0.005, n_samples=5000)
    assert b["p_rope"] > 0.9 and np.isclose(b["p_left"] + b["p_rope"] + b["p_right"], 1)


def test_welch_and_power():
    rng = np.random.default_rng(4)
    w = st.welch_anova([rng.normal(m, 1, 20) for m in (0, 0, 3)]); assert w["p"] < 1e-4
    assert np.isclose(st.paired_mde(0.0015, 10), 0.00149, atol=2e-5)
