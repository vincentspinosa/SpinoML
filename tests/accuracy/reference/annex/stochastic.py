"""Stochastic predictions computations (Proving scientific accuracy §3.3, §3.6).
bootstrap — SpinoML's resamples and statistic values injected, then scipy.stats.bootstrap's own interval code (np.percentile for "percentile", scipy's _bca_interval for
  "bca"); output [low, high].
coverage — Wilson: the exact coverage Σₖ pmf(k)·1[p ∈ CI(k)] with statsmodels' intervals; bootstrap
  percentile: a simulation with scipy.stats.bootstrap on 1 000 datasets, compared with SpinoML's simulated
  coverage by a two-proportion z (output [z], SpinoML's side 0; within the 99 % margin: |z| ≤ 2.576).
calibration — SpinoML's p-values under the null (sent): KS uniformity p ≥ 0.001 (continuous tests) and the
  type I error at α = 0.05 within its 99 % binomial margin (discrete tests: at most α + margin);
  output [1, 1] when both hold.
uniformity — SpinoML's stream (sent): χ² on 1 000 equal bins, KS against U(0, 1), lag-1 and lag-2 serial
  correlation, runs up and down, the 64 bit frequencies (binomial, Bonferroni); output 1 per test with
  p ≥ 1e-4 (66 tests in all: family-wise false alarm rate under 1 %)."""
import json, math, sys
import numpy as np
from scipy import stats
from scipy.stats._resampling import _bca_interval

STATS = {
    "mean": lambda a, axis=-1: np.mean(a, axis=axis),
    "median": lambda a, axis=-1: np.median(a, axis=axis),
    "std": lambda a, axis=-1: np.std(a, ddof=1, axis=axis),
}


def bca(p, th, jk, alpha):
    """scipy.stats._resampling._bca_interval's formulas (mid-rank z0, jackknife acceleration) applied to given
    statistic values; checked against _bca_interval itself on each case's NumPy-computed values."""
    from scipy.special import ndtr, ndtri
    z0 = ndtri(((p < th).sum() + (p <= th).sum()) / (2 * len(p)))
    U = (len(jk) - 1) * (jk.mean() - jk)
    # All jackknife values equal: â = 0/0, which scipy turns into rounding noise; SpinoML takes 0 (divergence).
    a = 0.0 if jk.min() == jk.max() else (U ** 3).sum() / len(jk) ** 3 / 6 / ((U ** 2).sum() / len(jk) ** 2) ** 1.5
    za, z1 = ndtri(alpha), -ndtri(alpha)
    return float(ndtr(z0 + (z0 + za) / (1 - a * (z0 + za)))), float(ndtr(z0 + (z0 + z1) / (1 - a * (z0 + z1))))


def one(item, c):
    if item == "bootstrap":
        x = np.array(c["x"], float)
        f = STATS[c["stat"]]
        # The statistic is the user's function, so SpinoML's own values of it are used (θ̂, θ*, jackknife):
        # a mean of rounded values recomputed in NumPy (pairwise summation) can differ in the last bit and
        # turn a tie with θ̂ into a strict inequality. The interval code is what is compared.
        theta = np.array(c["theta"], float)
        alpha = (1 - c["level"]) / 2
        if c["method"] == "percentile":
            lo, hi = alpha, 1 - alpha
        else:
            tn = np.array([f(x[np.array(idx)]) for idx in c["resamples"]])
            jn = np.array([f(np.delete(x, i)) for i in range(len(x))])
            mine = bca(tn, f(x), jn, alpha)
            s_lo, s_hi = _bca_interval((x,), f, axis=-1, alpha=alpha, theta_hat_b=tn[None, :], batch=None)[:2]
            if jn.min() != jn.max():
                assert abs(mine[0] - float(np.squeeze(s_lo))) <= 1e-12 and abs(mine[1] - float(np.squeeze(s_hi))) <= 1e-12, "bca() ≠ scipy"
            lo, hi = bca(theta, c["estimate"], np.array(c["jack"], float), alpha)
        return [float(np.percentile(theta, lo * 100)), float(np.percentile(theta, hi * 100))]
    if item == "coverage":
        if c["kind"] == "wilson":
            from statsmodels.stats.proportion import proportion_confint
            n, p = c["n"], c["p"]
            cov = 0.0
            for k in range(n + 1):
                lo, hi = proportion_confint(k, n, alpha=1 - c["level"], method="wilson")
                if lo <= p <= hi:
                    cov += stats.binom.pmf(k, n, p)
            return [cov]
        rng = np.random.default_rng(c["seed"])
        hits = 0
        S = c["sims"]
        for _ in range(S):
            x = rng.normal(c["mu"], 1.0, c["n"])
            r = stats.bootstrap((x,), STATS[c["stat"]], n_resamples=c["B"], confidence_level=c["level"], method="percentile", random_state=rng)
            hits += r.confidence_interval.low <= c["true"] <= r.confidence_interval.high
        a, b = c["spinoCoverage"], hits / S
        se = math.sqrt(max(1e-12, a * (1 - a) / S + b * (1 - b) / S))
        return [(b - a) / se]
    if item == "calibration":
        p = np.array(c["p"], float)
        p = p[np.isfinite(p)]
        n = len(p)
        rate = np.mean(p <= 0.05)
        margin = 2.576 * math.sqrt(0.05 * 0.95 / n)  # 99 % binomial margin (§4)
        ok_rate = rate <= 0.05 + margin if c["discrete"] else abs(rate - 0.05) <= margin
        ok_ks = c["discrete"] or stats.kstest(p, "uniform").pvalue >= 1e-3
        return [1 if ok_ks else 0, 1 if ok_rate else 0]
    if item == "uniformity":
        u = np.array(c["u"], float)
        n = len(u)
        out = []
        out.append(stats.chisquare(np.bincount(np.minimum((u * 1000).astype(int), 999), minlength=1000)).pvalue)
        out.append(stats.kstest(u, "uniform").pvalue)
        for lag in (1, 2):
            r = np.corrcoef(u[:-lag], u[lag:])[0, 1]
            out.append(2 * stats.norm.sf(abs(r) * math.sqrt(n - lag)))
        d = np.sign(np.diff(u))
        runs = 1 + np.sum(d[1:] != d[:-1])
        m = (2 * n - 1) / 3
        v = (16 * n - 29) / 90
        out.append(2 * stats.norm.sf(abs(runs - m) / math.sqrt(v)))
        bits = np.array(c["bits"], float)
        nb = c["nBits"]
        pb = [2 * stats.norm.sf(abs(b - nb / 2) / math.sqrt(nb / 4)) for b in bits]
        out.append(min(1.0, min(pb) * 64))
        # 6 tests × 11 streams: each at p ≥ 1e-4 keeps the family-wise false alarm rate under 1 %.
        return [1 if p >= 1e-4 else 0 for p in out]
    raise ValueError(item)


d = json.load(sys.stdin)
print(json.dumps({"results": [one(d["item"], c) for c in d["cases"]]}))
