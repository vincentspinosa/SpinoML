"""Special functions against their exact values (mpmath at 50 significant digits, from the exact double
inputs; Proving scientific accuracy §3.1.3). SciPy is not used as the reference here: its own errors reach
2e-11 (t quantile at df = 1: tan(0.475π) = 12.706204736174705, scipy.stats.t.ppf gives 12.706204736432095).
Each case: {"f": name, "x": [...], ("df" | "k" | "p"): [...], "out": "value" | "over_x"}."""
import json, math, sys
import mpmath as mp

mp.mp.dps = 50


def fl(v):
    if v is None:
        return None
    if mp.isnan(v):
        return None
    if mp.isinf(v):
        return "inf" if v > 0 else "-inf"
    return float(v)


def erf(x):
    return mp.erf(x)


def erfinv(y):
    if mp.isnan(y) or abs(y) > 1:
        return mp.nan
    if y == 1:
        return mp.inf
    if y == -1:
        return -mp.inf
    if y == 0:
        return mp.mpf(0)
    # Solve erfc(x) = 1 − |y| (exact in mp) by Newton from erfinv's own estimate.
    s = 1 if y > 0 else -1
    q = 1 - abs(y)
    x = mp.erfinv(abs(y)) if q > mp.mpf("1e-30") else mp.sqrt(-mp.log(q * mp.sqrt(mp.pi)))
    for _ in range(100):
        f = mp.erfc(x) - q
        d = -2 / mp.sqrt(mp.pi) * mp.exp(-x * x)
        nx = x - f / d
        if abs(nx - x) < mp.mpf(10) ** -45 * max(1, abs(x)):
            x = nx
            break
        x = nx
    return s * x


def ncdf(x):
    return mp.erfc(-x / mp.sqrt(2)) / 2


def norm_ppf(p):
    if mp.isnan(p) or p < 0 or p > 1:
        return mp.nan
    if p == 0:
        return -mp.inf
    if p == 1:
        return mp.inf
    # Φ⁻¹(p) = −√2 · erfcinv(2p): solve erfc(t) = 2p.
    q = 2 * p
    if q < 1:
        return -mp.sqrt(2) * erfinv(1 - q) if q > mp.mpf("1e-30") else -mp.sqrt(2) * _erfcinv_small(q)
    return mp.sqrt(2) * erfinv(q - 1)


def _erfcinv_small(q):
    x = mp.sqrt(-mp.log(q * mp.sqrt(mp.pi)))
    for _ in range(200):
        f = mp.erfc(x) - q
        d = -2 / mp.sqrt(mp.pi) * mp.exp(-x * x)
        nx = x - f / d
        if abs(nx - x) < mp.mpf(10) ** -45 * x:
            return nx
        x = nx
    return x


def t_cdf_sf(t, df):
    x = df / (df + t * t)
    tail = mp.betainc(df / 2, mp.mpf(1) / 2, 0, x, regularized=True) / 2
    return (tail, 1 - tail) if t < 0 else (1 - tail, tail)


def t_pdf(t, df):
    return mp.gamma((df + 1) / 2) / (mp.sqrt(df * mp.pi) * mp.gamma(df / 2)) * (1 + t * t / df) ** (-(df + 1) / 2)


def t_ppf(p, df):
    """Newton on the exact cdf from the normal quantile (the t density is log-concave near the target)."""
    if p == mp.mpf(1) / 2:
        return mp.mpf(0)
    lo, hi = mp.mpf(-1), mp.mpf(1)
    while t_cdf_sf(lo, df)[0] > p:
        lo *= 2
    while t_cdf_sf(hi, df)[0] < p:
        hi *= 2
    t = (lo + hi) / 2
    for _ in range(400):
        f = t_cdf_sf(t, df)[0] - p
        if f > 0:
            hi = t
        else:
            lo = t
        nt = t - f / t_pdf(t, df)
        if not (lo < nt < hi):
            nt = (lo + hi) / 2
        if abs(nt - t) <= mp.mpf(10) ** -40 * max(1, abs(nt)):
            return nt
        t = nt
    return t


def nl(sf):
    return -mp.log10(sf) if sf > 0 else None


def one(c):
    f = c["f"]
    xs = [mp.mpf(v) if v is not None else mp.nan for v in c["x"]]
    if f == "erf":
        # over_x: the correctly rounded erf(x), divided by x in float64 (as SpinoML's value is).
        return [fl(float(erf(x)) / float(x) if c.get("out") == "over_x" else erf(x)) for x in xs]
    if f == "erfinv":
        return [fl(erfinv(x)) for x in xs]
    if f == "norm_ppf":
        return [fl(norm_ppf(x)) for x in xs]
    out = []
    for i, x in enumerate(xs):
        if f == "t_cdf":
            d = mp.mpf(c["df"][i])
            cdf, sf = t_cdf_sf(x, d)
            out += [fl(cdf), fl(nl(sf)), fl(t_ppf(mp.mpf(c["p"][i]), d))]
        else:
            k = mp.mpf(c["k"][i])
            cdf = mp.gammainc(k / 2, 0, x / 2, regularized=True)
            sf = mp.gammainc(k / 2, x / 2, mp.inf, regularized=True)
            out += [fl(cdf), fl(nl(sf))]
    return out


d = json.load(sys.stdin)
print(json.dumps({"results": [one(c) for c in d["cases"]]}))
