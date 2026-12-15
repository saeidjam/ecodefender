from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats


# --------------------------------------------------------------------- rates
def clopper_pearson(k: int, n: int, alpha: float = 0.05):
    lo = 0.0 if k == 0 else stats.beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)


# ---------------------------------------------------------------- bootstrap
def bootstrap_ci(stat: Callable[..., float], *arrays, n_boot: int = 1000, alpha: float = 0.05,
                 seed: int = 0, stratify: Optional[np.ndarray] = None):
    """Percentile bootstrap CI of ``stat(*arrays)`` resampling rows jointly.

    ``stratify`` (e.g. labels) keeps class counts fixed, which is required for
    AUROC on imbalanced data.
    """
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    groups = [np.arange(n)] if stratify is None else [np.flatnonzero(stratify == g) for g in np.unique(stratify)]
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        vals[b] = stat(*[a[idx] for a in arrays])
    return float(stat(*arrays)), tuple(np.quantile(vals, [alpha / 2, 1 - alpha / 2]))


def cluster_bootstrap(df: pd.DataFrame, cluster: str, stat: Callable[[pd.DataFrame], float],
                      n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    """Resample whole clusters (e.g. gateways) with replacement."""
    rng = np.random.default_rng(seed)
    ids = df[cluster].unique()
    parts = {i: df[df[cluster] == i] for i in ids}
    vals = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.choice(ids, len(ids), replace=True)
        vals[b] = stat(pd.concat([parts[i] for i in pick], ignore_index=True))
    return float(stat(df)), tuple(np.quantile(vals, [alpha / 2, 1 - alpha / 2]))


# ------------------------------------------------------------------ omnibus
def friedman(perf: pd.DataFrame, higher_is_better: bool = True) -> Dict:
    """perf: rows = blocks (dataset x seed), columns = detectors."""
    X = perf.to_numpy(float)
    N, k = X.shape
    ranks = stats.rankdata(-X if higher_is_better else X, axis=1)
    R = ranks.mean(0)
    chi2 = 12 * N / (k * (k + 1)) * (np.sum(R ** 2) - k * (k + 1) ** 2 / 4)
    p_chi = stats.chi2.sf(chi2, k - 1)
    ff = (N - 1) * chi2 / (N * (k - 1) - chi2) if N * (k - 1) != chi2 else np.inf
    p_ff = stats.f.sf(ff, k - 1, (k - 1) * (N - 1))
    return dict(avg_ranks=pd.Series(R, index=perf.columns).sort_values(), chi2=float(chi2), p_chi2=float(p_chi),
                iman_davenport=float(ff), p_iman_davenport=float(p_ff), N=N, k=k,
                cd=nemenyi_cd(k, N))


def nemenyi_cd(k: int, N: int, alpha: float = 0.05) -> float:
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    return float(q * np.sqrt(k * (k + 1) / (6 * N)))


def nemenyi_cliques(avg_ranks: pd.Series, cd: float) -> List[List[str]]:
    """Maximal groups whose rank range is below CD (for CD diagrams)."""
    r = avg_ranks.sort_values()
    names, vals = list(r.index), r.to_numpy()
    cliques = []
    for i in range(len(vals)):
        j = i
        while j + 1 < len(vals) and vals[j + 1] - vals[i] < cd:
            j += 1
        if j > i:
            grp = names[i:j + 1]
            if not any(set(grp) <= set(c) for c in cliques):
                cliques.append(grp)
    return cliques


# ----------------------------------------------------------------- pairwise
def holm(pvals: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvals, float)
    order = np.argsort(p); m = len(p)
    adj = np.empty(m); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def rank_biserial(d: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation (Kerby): (W+ - W-) / (W+ + W-)."""
    d = np.asarray(d, float); d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = stats.rankdata(np.abs(d))
    wp, wm = r[d > 0].sum(), r[d < 0].sum()
    return float((wp - wm) / (wp + wm))


def cohens_dz(d: np.ndarray) -> float:
    d = np.asarray(d, float)
    sd = d.std(ddof=1)
    return float(d.mean() / sd) if sd > 0 else float("inf") * np.sign(d.mean())


def pairwise_vs(perf: pd.DataFrame, target: str, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Wilcoxon (exact when possible) of ``target`` vs every other column, Holm-corrected."""
    rows = []
    rng = np.random.default_rng(seed)
    for col in perf.columns:
        if col == target:
            continue
        d = (perf[target] - perf[col]).to_numpy(float)
        try:
            p = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided", method="auto").pvalue
        except ValueError:
            p = 1.0
        boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
        rows.append(dict(baseline=col, mean_diff=float(d.mean()),
                         ci_lo=float(np.quantile(boots, 0.025)), ci_hi=float(np.quantile(boots, 0.975)),
                         wins=int((d > 0).sum()), n=len(d), rank_biserial=rank_biserial(d),
                         dz=cohens_dz(d), p=float(p)))
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p"].to_numpy())
    return out


# ---------------------------------------------------------------- decisions
def mcnemar(pred_a: np.ndarray, pred_b: np.ndarray, exact_below: int = 25) -> Dict:
    """McNemar test on paired binary decisions (apply separately to attacks and benign).

    b = A positive & B negative; c = A negative & B positive.
    """
    a = np.asarray(pred_a).astype(bool); bb = np.asarray(pred_b).astype(bool)
    b = int((a & ~bb).sum()); c = int((~a & bb).sum())
    if b + c == 0:
        return dict(b=b, c=c, statistic=0.0, p=1.0, test="none")
    if b + c < exact_below:
        p = stats.binomtest(min(b, c), b + c, 0.5).pvalue
        return dict(b=b, c=c, statistic=float(min(b, c)), p=float(p), test="exact")
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    return dict(b=b, c=c, statistic=float(chi2), p=float(stats.chi2.sf(chi2, 1)), test="chi2_cc")


# -------------------------------------------------------------- equivalence
def tost_paired(d: np.ndarray, margin: float, alpha: float = 0.05) -> Dict:
    """Two one-sided t-tests for |mean(d)| < margin on paired differences."""
    d = np.asarray(d, float); n = len(d)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    t_lo = (m + margin) / se; t_hi = (m - margin) / se
    p_lo = stats.t.sf(t_lo, n - 1); p_hi = stats.t.cdf(t_hi, n - 1)
    tcrit = stats.t.ppf(1 - alpha, n - 1)
    return dict(mean=float(m), ci90=(float(m - tcrit * se), float(m + tcrit * se)),
                p_lower=float(p_lo), p_upper=float(p_hi), p=float(max(p_lo, p_hi)),
                equivalent=bool(max(p_lo, p_hi) < alpha), margin=margin)


def bayesian_signed_rank(d: np.ndarray, rope: float, n_samples: int = 20000, seed: int = 0) -> Dict:
    """Bayesian signed-rank test (Benavoli et al., JMLR 2017).

    Dirichlet-process posterior with one prior pseudo-observation at 0.
    Returns posterior probabilities that the mean difference lies left of,
    inside, or right of the ROPE [-rope, rope] (as the region of max mass).
    """
    rng = np.random.default_rng(seed)
    z = np.concatenate([[0.0], np.asarray(d, float)])
    n = len(z)
    S = (z[:, None] + z[None, :]) / 2.0            # Walsh averages
    lb = S < -rope; rb = S > rope
    left, right, inside = lb.astype(float), rb.astype(float), (~(lb | rb)).astype(float)
    W = rng.dirichlet(np.ones(n), size=n_samples)   # (samples, n)
    pl = np.einsum("si,ij,sj->s", W, left, W)
    pr = np.einsum("si,ij,sj->s", W, right, W)
    pi_ = np.einsum("si,ij,sj->s", W, inside, W)
    winner = np.argmax(np.stack([pl, pi_, pr], 1), 1)
    return dict(p_left=float((winner == 0).mean()), p_rope=float((winner == 1).mean()),
                p_right=float((winner == 2).mean()), rope=rope)


# ---------------------------------------------------------------- gateways
def welch_anova(groups: Sequence[np.ndarray]) -> Dict:
    k = len(groups); n = np.array([len(g) for g in groups], float)
    m = np.array([np.mean(g) for g in groups]); v = np.array([np.var(g, ddof=1) for g in groups])
    v = np.maximum(v, 1e-300)
    w = n / v; mw = np.sum(w * m) / np.sum(w)
    A = np.sum(w * (m - mw) ** 2) / (k - 1)
    tmp = np.sum((1 - w / np.sum(w)) ** 2 / (n - 1))
    F = A / (1 + 2 * (k - 2) / (k ** 2 - 1) * tmp)
    df2 = (k ** 2 - 1) / (3 * tmp)
    allv = np.concatenate(groups)
    sst = ((allv - allv.mean()) ** 2).sum()
    eta2 = sum(len(g) * (np.mean(g) - allv.mean()) ** 2 for g in groups) / sst if sst > 0 else float("nan")
    return dict(F=float(F), df1=k - 1, df2=float(df2), p=float(stats.f.sf(F, k - 1, df2)), eta2=float(eta2))


def mixed_model(df: pd.DataFrame, formula: str = "e_inc_uJ ~ C(detector, Treatment('AE-IF (conv.)'))",
                group: str = "gateway", vc: Optional[Dict[str, str]] = None):
    """Linear mixed model with random intercept per gateway (and optional
    variance components, e.g. {'window': '0 + C(window)'}). Requires
    ``statsmodels``; an equivalent lme4 script is provided in stats/mixed_model.R.
    """
    try:
        import statsmodels.formula.api as smf
    except ImportError as exc:  # pragma: no cover
        raise ImportError("pip install statsmodels  (or use stats/mixed_model.R)") from exc
    model = smf.mixedlm(formula, df, groups=df[group], vc_formula=vc)
    res = model.fit(reml=True)
    var_g = float(res.cov_re.iloc[0, 0]); var_e = float(res.scale)
    return res, dict(icc_gateway=var_g / (var_g + var_e))


# -------------------------------------------------------------------- power
def paired_mde(sd_diff: float, n: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Minimum detectable mean paired difference for a two-sided paired t-test."""
    return float((stats.t.ppf(1 - alpha / 2, n - 1) + stats.t.ppf(power, n - 1)) * sd_diff / np.sqrt(n))
