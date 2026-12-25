"""Formula functions against NumPy / SciPy / pandas (Proving scientific accuracy §3.5.6). Case: {"py": a
NumPy expression over a, b, c (float arrays, NaN = missing), "cols": [[...], ...]}. A result that is not a
finite number is missing (SpinoML's documented rule). round(x, d) rounds halves away from zero on the
decimal value as typed (Decimal(repr(x)))."""
import json, math, sys
from decimal import Decimal, ROUND_HALF_UP, getcontext
import numpy as np
import pandas as pd
from scipy import special

np.seterr(all="ignore")
getcontext().prec = 1000


def rnd(x, d=0):
    out = []
    for v in np.atleast_1d(x):
        if not np.isfinite(v):
            out.append(np.nan)
            continue
        q = Decimal(1).scaleb(-int(d))
        out.append(float(Decimal(repr(float(v))).quantize(q, rounding=ROUND_HALF_UP)))
    return np.array(out)


def rows(*cols):
    return pd.concat([pd.Series(c) for c in cols], axis=1)


NS = {
    "np": np, "pd": pd, "special": special, "rnd": rnd, "rows": rows,
    "mod": lambda a, b: np.where(b == 0, np.nan, np.mod(a, np.where(b == 0, 1, b))),
    "bcast": lambda v, a: np.full(len(a), v),
    "rank": lambda a: pd.Series(a).rank(method="average").to_numpy(),
    "where": lambda c, x, y: np.where(np.isnan(c), np.nan, np.where(c != 0, x, y)),
    "fact": lambda n: special.factorial(n, exact=False),
}


def one(c):
    env = dict(NS)
    for name, col in zip("abc", c["cols"]):
        env[name] = np.array([np.nan if v is None else float(v) for v in col])
    v = np.asarray(eval(c["py"], env), dtype=float)
    if v.ndim == 0:
        v = np.full(len(c["cols"][0]), float(v))
    return [float(x) if np.isfinite(x) else None for x in v]


d = json.load(sys.stdin)
print(json.dumps({"results": [one(c) for c in d["cases"]]}))
