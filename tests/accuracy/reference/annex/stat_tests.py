"""Comparison tests, Wilson intervals and extrapolation measures (Proving scientific accuracy §3.6).
mcnemar: statsmodels mcnemar (exact binomial, or χ² with continuity correction); paired_t: scipy ttest_rel;
corrected_t: Nadeau & Bengio's corrected resampled t (NumPy); wilcoxon: scipy.stats.wilcoxon (two-sided,
zero_method "wilcox", method "auto"); delong: an independent NumPy implementation of Sun & Xu's fast DeLong;
wilson: statsmodels proportion_confint(method="wilson"); ranges / mahalanobis: NumPy / SciPy."""
import json, math, sys
import numpy as np
from scipy import stats
from scipy.spatial.distance import mahalanobis


def fl(v):
    v = float(v)
    return None if math.isnan(v) else v


def midrank(x):
    order = np.argsort(x, kind="mergesort")
    z = x[order]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = t
    return out


def delong(y, s1, s2):
    y = np.asarray(y)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    m, n = len(pos), len(neg)
    aucs, v10, v01 = [], [], []
    for s in (np.asarray(s1, float), np.asarray(s2, float)):
        tx, ty, tz = midrank(s[pos]), midrank(s[neg]), midrank(np.concatenate([s[pos], s[neg]]))
        auc = tz[:m].sum() / (m * n) - (m + 1.0) / (2.0 * n)
        aucs.append(auc)
        v10.append((tz[:m] - tx) / n)
        v01.append(1.0 - (tz[m:] - ty) / m)
    sx = np.cov(np.vstack(v10))
    sy = np.cov(np.vstack(v01))
    S = sx / m + sy / n
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    if not var > 1e-15 * max(1e-300, S[0, 0] + S[1, 1]):
        var = 0.0  # zero up to rounding (identical or perfectly separating scores)
    se = math.sqrt(var) if var > 0 else 0.0
    z = (aucs[0] - aucs[1]) / se if se > 0 else float("nan")
    p = 2 * stats.norm.sf(abs(z)) if se > 0 else float("nan")
    return [aucs[0], aucs[1], z, p, se]


def one(item, c):
    if item == "mcnemar":
        from statsmodels.stats.contingency_tables import mcnemar
        if not c["exact"] and c["b"] + c["c"] == 0:
            return [None, None]  # (|b − c| − 1)² / 0: undefined (statsmodels returns inf)
        r = mcnemar([[0, c["b"]], [c["c"], 0]], exact=c["exact"], correction=True)
        return [fl(r.statistic), fl(r.pvalue)]
    if item == "paired_t":
        d = np.array(c["d"], float)
        if d.var() == 0:
            return [None, None, None, None]  # zero variance: t undefined (scipy returns ±inf or NaN)
        r = stats.ttest_rel(d, np.zeros_like(d))
        return [fl(r.statistic), fl(r.pvalue), len(d) - 1, fl(d.mean())]
    if item == "corrected_t":
        d = np.array(c["d"], float)
        k = len(d)
        v = d.var(ddof=1)
        if not v > 0:
            return [None, None, None, None]
        t = d.mean() / math.sqrt((1.0 / k + c["ratio"]) * v)
        p = 2 * stats.t.sf(abs(t), k - 1)
        return [fl(t), fl(p), k - 1, fl(d.mean())]
    if item == "wilcoxon":
        # SpinoML's documented rule (as R's wilcox.test): zero differences dropped, then the exact null
        # distribution when n ≤ 50 without ties, else the normal approximation with the tie correction.
        # scipy 1.13's "auto" differs: approximation whenever zeros are present, and the no-ties "exact"
        # distribution even with tied ranks. SciPy computes both methods here.
        d = np.array(c["d"], float)
        d = d[d != 0]
        if len(d) == 0:
            return [None, None]
        ties = len(np.unique(np.abs(d))) < len(d)
        method = "exact" if len(d) <= 50 and not ties else "approx"
        r = stats.wilcoxon(d, zero_method="wilcox", method=method, correction=False)
        return [fl(r.statistic), fl(r.pvalue)]
    if item == "delong":
        return [fl(v) for v in delong(c["y"], c["s1"], c["s2"])]
    if item == "wilson":
        from statsmodels.stats.proportion import proportion_confint
        lo, hi = proportion_confint(c["k"], c["n"], alpha=1 - c["level"], method="wilson")
        return [fl(lo), fl(hi)]
    if item == "ranges":
        T = np.array(c["train"], float)
        Q = np.array(c["new"], float)
        mn, mx = T.min(0), T.max(0)
        flags = ((Q < mn) | (Q > mx)).astype(float).ravel().tolist()
        return mn.tolist() + mx.tolist() + flags
    if item == "mahalanobis":
        # Exact reference (mpmath, 40 digits): the covariance (ddof 1, plus SpinoML's reported ridge) and the
        # solve are carried out on the exact double inputs; NumPy's inverse loses cond·ε on near-singular data.
        import mpmath as mp
        mp.mp.dps = 40
        T = [[mp.mpf(v) for v in r] for r in c["train"]]
        Q = [[mp.mpf(v) for v in r] for r in c["new"]]
        n, p = len(T), len(T[0])
        mu = [mp.fsum(r[j] for r in T) / n for j in range(p)]
        C = mp.matrix(p, p)
        for a in range(p):
            for b in range(a + 1):
                v = mp.fsum((r[a] - mu[a]) * (r[b] - mu[b]) for r in T) / (n - 1)
                C[a, b] = v
                C[b, a] = v
        for a in range(p):
            C[a, a] += mp.mpf(c["ridge"])
        Ci = C ** -1

        def d2(x):
            v = mp.matrix([x[j] - mu[j] for j in range(p)])
            return (v.T * Ci * v)[0]

        d2t = sorted(float(d2(r)) for r in T)
        ref = d2t if n <= 2001 else [d2t[int(math.floor(t * (n - 1) / 2000 + 0.5))] for t in range(2001)]
        dq = [float(d2(r)) for r in Q]
        pct = [100.0 * int(np.searchsorted(ref, v, side="right")) / len(ref) for v in dq]
        return dq + pct
    raise ValueError(item)


d = json.load(sys.stdin)
print(json.dumps({"results": [one(d["item"], c) for c in d["cases"]]}))
