"""References for the operations of A1 part 3 (Proving scientific accuracy §3.5); same protocol as ops.py.

stdin:  {"cases": [{"op", "corpus" | "data", "types", "columns", "params", "roles", "others", "train", "ref"}]}
stdout: {"results": [{"names", "rows", "cols"} | {"error"}]}

Conventions (as SpinoML documents them):
- Fitted operations learn on the training rows ("train", or every row without a split).
- Precision: where SpinoML keeps a fitted state of doubles (μ, σ, median, quantile range…), the reference
  is the exact result of the operation on that state, correctly rounded: the state itself is the
  correctly rounded exact statistic (fractions; 80-digit decimal roots).
- New columns: inserted right after their source column (one source) or after the last selected column
  (several sources); row-wise aggregates and vector operations at the end.
"""

import decimal
import json
import math
import os
import sys
from fractions import Fraction as F

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ops import _fit_values, _median, _num, _quantile, _train, corpus_frame, frame, table  # noqa: E402

from common import emit  # noqa: E402

decimal.getcontext().prec = 80
D = decimal.Decimal


def dec(fr):
    return D(fr.numerator) / D(fr.denominator)


def rd(fr):
    """Correctly rounded double of an exact fraction."""
    return float(fr)


def F_sqrt(fr):
    """√fr to 80 digits, as a fraction (good to far below one ulp)."""
    return F(dec(fr).sqrt())


def insert_after(df, anchor, new):
    """Insert the columns of `new` (dict name → list) right after column `anchor`."""
    cols = list(df.columns)
    i = cols.index(anchor) + 1
    out = df.copy()
    for k, (name, vals) in enumerate(new.items()):
        out.insert(i + k, name, vals)
    return out


def numeric(df, c):
    return [None if not _num(v) else float(v) for v in df[c]]


def put(df, c, vals):
    df[c] = pd.Series([np.nan if v is None else v for v in vals], dtype="float64", index=df.index)


# ---------------------------------------------------------------- scaling


def scale_standard(df, cols, p, train=None, **_):
    tr = _train(df, train)
    d = df.copy()
    for c in cols:
        vals = [F(v) for v in _fit_values(df, c, tr)]
        mu = sum(vals) / len(vals)
        var = sum((v - mu) ** 2 for v in vals) / len(vals)
        mu_d = F(rd(mu)) if p.get("withMean", True) else F(0)
        sd = F(rd(F_sqrt(var))) if p.get("withStd", True) else F(1)
        if sd == 0:
            sd = F(1)
        put(d, c, [None if v is None else rd((F(v) - mu_d) / sd) for v in numeric(df, c)])
    return d, range(len(d))


def scale_maxabs(df, cols, p, train=None, **_):
    tr = _train(df, train)
    d = df.copy()
    for c in cols:
        m = max((abs(F(v)) for v in _fit_values(df, c, tr)), default=F(0))
        m = m or F(1)
        put(d, c, [None if v is None else rd(F(v) / m) for v in numeric(df, c)])
    return d, range(len(d))


def scale_robust(df, cols, p, train=None, **_):
    tr = _train(df, train)
    d = df.copy()
    for c in cols:
        sv = sorted(F(v) for v in _fit_values(df, c, tr))
        med = F(rd(_median(sv))) if p.get("withCentering", True) else F(0)
        lo = _quantile(sv, p.get("quantileLow", 25) / 100)
        hi = _quantile(sv, p.get("quantileHigh", 75) / 100)
        s = F(rd(F(rd(hi)) - F(rd(lo)))) if p.get("withScaling", True) else F(1)
        s = s or F(1)
        put(d, c, [None if v is None else rd((F(v) - med) / s) for v in numeric(df, c)])
    return d, range(len(d))


def normalize_rows(df, cols, p, **_):
    d = df.copy()
    X = [numeric(df, c) for c in cols]
    out = [[None] * len(df) for _ in cols]
    for i in range(len(df)):
        row = [x[i] for x in X]
        # Missing cells stay missing and the norm is over the present cells (scikit-learn refuses NaN).
        fr = [F(v) for v in row if v is not None]
        if not fr:
            continue
        if p["norm"] == "l1":
            nrm = sum(abs(v) for v in fr)
        elif p["norm"] == "max":
            nrm = max(abs(v) for v in fr)
        else:
            nrm = F_sqrt(sum(v * v for v in fr))
        for k, v in enumerate(row):
            out[k][i] = None if v is None else (v if nrm == 0 else rd(F(v) / nrm))
    for k, c in enumerate(cols):
        put(d, c, out[k])
    return d, range(len(d))


# ---------------------------------------------------------------- element-wise


def _finite(y):
    return y if y is not None and math.isfinite(y) else None


def math_ops(df, cols, p, **_):
    d = df.copy()
    with np.errstate(all="ignore"):
        for c in cols:
            out = []
            for v in numeric(df, c):
                for op in p["operations"]:
                    if v is None:
                        break
                    t = op.replace(" ", "")
                    if t in ("log", "log2", "log10"):
                        v = getattr(np, t)(v) if v > 0 else None
                    elif t == "sqrt":
                        v = math.sqrt(v) if v >= 0 else None
                    elif t == "abs":
                        v = abs(v)
                    else:
                        k = float(t[1:])
                        v = {"+": lambda: v + k, "-": lambda: v - k, "*": lambda: v * k, "/": lambda: v / k if k != 0 else math.nan, "^": lambda: float(np.power(v, k))}[t[0]]()
                    v = _finite(float(v)) if v is not None else None
                out.append(v)
            put(d, c, out)
    return d, range(len(d))


def log(df, cols, p, **_):
    d = df.copy()
    b, sh = p.get("base", "e"), p.get("shift", 0)
    for c in cols:
        out = []
        for v in numeric(df, c):
            if v is None:
                out.append(None)
            elif b == "log1p":
                out.append(math.log1p(v) if v > -1 else None)
            else:
                x = v + sh
                out.append(_finite(float({"e": np.log, "2": np.log2, "10": np.log10}[b](x))) if x > 0 else None)
        put(d, c, out)
    return d, range(len(d))


def clip(df, cols, p, **_):
    d = df.copy()
    lo, hi = p.get("lower"), p.get("upper")
    for c in cols:
        out = []
        for v in numeric(df, c):
            if v is not None and lo is not None:
                v = max(v, lo)
            if v is not None and hi is not None:
                v = min(v, hi)
            out.append(v)
        put(d, c, out)
    return d, range(len(d))


def rank(df, cols, p, **_):
    d = df.copy()
    for c in cols:
        d[c] = pd.Series(numeric(df, c), dtype="float64").rank(method=p.get("method", "average"), pct=bool(p.get("pct")), na_option=p.get("naOption") or "keep")
    return d, range(len(d))


def cyclical_encode(df, cols, p, **_):
    d = df.copy()
    P = p["period"]
    for c in cols:
        x = numeric(df, c)
        new = {f"{c}_sin": [None if v is None else math.sin(2 * math.pi * v / P) for v in x], f"{c}_cos": [None if v is None else math.cos(2 * math.pi * v / P) for v in x]}
        d = insert_after(d, c, {k: pd.Series(v, dtype="float64") for k, v in new.items()})
        if p.get("dropOriginal"):
            d = d.drop(columns=c)
    return d, range(len(d))


def polynomial_features(df, cols, p, **_):
    from itertools import combinations, combinations_with_replacement

    order = [c for c in df.columns if c in cols]
    X = {c: numeric(df, c) for c in order}
    new = {}
    for deg in range(2, p["degree"] + 1):
        it = combinations(order, deg) if p.get("interactionOnly") else combinations_with_replacement(order, deg)
        for term in it:
            counts = {}
            for c in term:
                counts[c] = counts.get(c, 0) + 1
            name = "*".join(f"{c}^{k}" if k > 1 else c for c, k in counts.items())
            vals = []
            for i in range(len(df)):
                if any(X[c][i] is None for c in term):
                    vals.append(None)
                    continue
                prod = F(1)
                for c in term:
                    prod *= F(X[c][i])
                vals.append(rd(prod))
            new[name] = pd.Series(vals, dtype="float64")
    return insert_after(df, order[-1], new), range(len(df))


def row_aggregate(df, cols, p, **_):
    d = df.copy()
    X = [numeric(df, c) for c in cols]
    for st in p.get("stats", ["mean"]):
        vals = []
        for i in range(len(df)):
            r = [F(x[i]) for x in X if x[i] is not None]
            n = len(r)
            if st == "count":
                vals.append(float(n))
                continue
            if n == 0 and st == "sum":
                vals.append(0.0)  # pandas: the sum of nothing is 0 (min_count=0)
                continue
            if n == 0 or (st == "std" and n < 2):
                vals.append(None)
                continue
            s = sum(r)
            vals.append({"sum": lambda: rd(s), "mean": lambda: rd(s / n), "std": lambda: rd(F_sqrt(sum((v - s / n) ** 2 for v in r) / (n - 1))), "min": lambda: rd(min(r)), "max": lambda: rd(max(r)), "l1": lambda: rd(sum(abs(v) for v in r)), "l2": lambda: rd(F_sqrt(sum(v * v for v in r)))}[st]())
        d[f'{p.get("prefix", "row")}_{st}'] = pd.Series(vals, dtype="float64")
    return d, range(len(d))


def vector_operation(df, cols, p, **_):
    A = [numeric(df, c) for c in cols]
    B = [numeric(df, c) for c in p["columnsB"]]
    vals = []
    for i in range(len(df)):
        a = [x[i] for x in A]
        b = [x[i] for x in B]
        if any(v is None for v in a + b):
            vals.append(None)
            continue
        a, b = [F(v) for v in a], [F(v) for v in b]
        op = p["operation"]
        if op == "dot":
            vals.append(rd(sum(x * y for x, y in zip(a, b))))
        elif op == "l1_distance":
            vals.append(rd(sum(abs(x - y) for x, y in zip(a, b))))
        elif op == "l2_distance":
            vals.append(rd(F_sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))))
        else:
            na, nb = sum(x * x for x in a), sum(y * y for y in b)
            vals.append(None if na == 0 or nb == 0 else rd(F(dec(sum(x * y for x, y in zip(a, b))) / (dec(na) * dec(nb)).sqrt())))
    d = df.copy()
    d[p.get("name", "vector_op")] = pd.Series(vals, dtype="float64")
    return d, range(len(d))


# ---------------------------------------------------------------- fitted transforms


def binning(df, cols, p, train=None, **_):
    """Uniform: sklearn.preprocessing.KBinsDiscretizer itself (linspace edges, searchsorted right).
    Quantile: exact (see below). Explicit edges: the user's thresholds, compared exactly, outer bins
    open-ended."""
    from sklearn.preprocessing import KBinsDiscretizer

    tr = _train(df, train)
    d = df.copy()
    for c in cols:
        x = numeric(df, c)
        fit = _fit_values(df, c, tr)
        if p["strategy"] == "explicit":
            inner = [F(e) for e in p["edges"][1:-1]]
            nb = len(p["edges"]) - 1
            b = [None if v is None else float(sum(1 for e in inner if F(v) >= e)) for v in x]
        elif min(fit) == max(fit):
            nb = 1
            b = [None if v is None else 0.0 for v in x]
        elif p["strategy"] == "uniform":
            k = KBinsDiscretizer(n_bins=p["nBins"], encode="ordinal", strategy="uniform", subsample=None).fit(np.array(fit, dtype=float).reshape(-1, 1))
            nb = int(k.n_bins_[0])
            b = [None if v is None else float(k.transform(np.array([[v]]))[0, 0]) for v in x]
        else:
            # Exact type-7 quantiles at the levels e / n, rounded to doubles (the fitted edges); repeated edges
            # removed (exact equality); numpy.searchsorted(inner, x, side="right"). scikit-learn's percentile
            # levels carry rounding noise and it drops bins narrower than 1e-8 (absolute): documented divergence.
            xs = sorted(F(v) for v in fit)
            n, nbin = len(xs), p["nBins"]
            edges = []
            for e in range(nbin + 1):
                h = F((n - 1) * e, nbin)
                j = int(h)
                q = xs[j] + (h - j) * ((xs[j + 1] if j + 1 < n else xs[j]) - xs[j])
                qd = rd(q)
                if not edges or qd > edges[-1]:
                    edges.append(qd)
            nb = len(edges) - 1
            inner = np.array(edges[1:-1], dtype=float)
            b = [None if v is None else float(int(np.searchsorted(inner, v, side="right"))) for v in x]
        if p.get("output", "ordinal") == "ordinal":
            put(d, c, b)
        else:
            new = {f"{c}_bin{j}": pd.Series([None if v is None else (1.0 if v == j else 0.0) for v in b], dtype="float64") for j in range(nb)}
            d = insert_after(d, c, new).drop(columns=c)
    return d, range(len(d))


def quantile_transform(df, cols, p, train=None, **_):
    """QuantileTransformer, exactly: quantiles at the levels i / (nq − 1) (type 7, exact, rounded to doubles:
    the fitted state), nq = min(nQuantiles, training values); the average of the forward and backward
    interpolations (ties → mid-rank), exact. scikit-learn computes the levels as linspace(0, 100, nq) / 100,
    whose rounding noise moves quantiles off tied values (a half-step difference on tied data)."""
    from scipy.stats import norm

    tr = _train(df, train)
    d = df.copy()
    for c in cols:
        xs = sorted(F(v) for v in _fit_values(df, c, tr))
        n = len(xs)
        nq = min(p.get("nQuantiles", 1000), n)
        q = []
        for i in range(nq):
            h = F(n - 1) * i / (nq - 1) if nq > 1 else F(0)
            lo = int(h)
            hi = min(lo + 1, n - 1)
            q.append(F(rd(xs[lo] + (h - lo) * (xs[hi] - xs[lo]))))
        out = []
        for v in numeric(df, c):
            if v is None:
                out.append(None)
                continue
            X = F(v)
            if X <= q[0]:
                u = F(0)
            elif X >= q[-1]:
                u = F(1)
            else:
                j = max(k for k in range(nq) if q[k] <= X)
                fwd = F(j, nq - 1) + ((X - q[j]) / (q[j + 1] - q[j]) * F(1, nq - 1) if q[j + 1] != q[j] else 0)
                jb = min(k for k in range(nq) if q[k] >= X)
                bwd = F(jb, nq - 1) - ((q[jb] - X) / (q[jb] - q[jb - 1]) * F(1, nq - 1) if q[jb - 1] != q[jb] else 0)
                u = (fwd + bwd) / 2
            if p.get("output", "uniform") == "normal":
                uc = min(max(rd(u), 1e-7), 1 - 1e-7)
                out.append(float(norm.ppf(uc)))
            else:
                out.append(rd(u))
        put(d, c, out)
    return d, range(len(d))


def _bc(x, lam):
    x = D(float(x))
    lam = D(float(lam))
    if lam == 0:
        return x.ln()
    return ((lam * x.ln()).exp() - 1) / lam


def _yj(x, lam):
    xd = D(float(x))
    lam = D(float(lam))
    if x >= 0:
        return (xd + 1).ln() if lam == 0 else (((lam) * (xd + 1).ln()).exp() - 1) / lam
    return -((1 - xd).ln()) if lam == 2 else -((((2 - lam) * (1 - xd).ln()).exp() - 1) / (2 - lam))


def _mle(xs, kind):
    from scipy.optimize import brent

    xs = np.asarray(xs, dtype=float)
    if kind == "box_cox":
        logx = np.log(xs)

        def nll(lam):
            t = logx if lam == 0 else np.expm1(lam * logx) / lam
            return -((lam - 1) * logx.sum() - len(xs) / 2 * np.log(t.var()))
    else:
        s = np.sign(xs) * np.log1p(np.abs(xs))

        def nll(lam):
            pos = xs >= 0
            t = np.empty_like(xs)
            t[pos] = np.log1p(xs[pos]) if lam == 0 else np.expm1(lam * np.log1p(xs[pos])) / lam
            t[~pos] = -np.log1p(-xs[~pos]) if lam == 2 else -np.expm1((2 - lam) * np.log1p(-xs[~pos])) / (2 - lam)
            return -(-len(xs) / 2 * np.log(t.var()) + (lam - 1) * s.sum())

    return float(brent(nll, brack=(-2, 2), tol=1e-12))


def _power(df, cols, p, train, kind):
    tr = _train(df, train)
    d = df.copy()
    f = _bc if kind == "box_cox" else _yj
    for c in cols:
        fit = _fit_values(df, c, tr)
        lam = p.get("lambda")
        lam = _mle(fit, kind) if lam is None else lam
        x = numeric(df, c)
        if kind == "box_cox" and any(v is not None and v <= 0 for v in x):
            raise ValueError("box-cox needs x > 0")
        t = [None if v is None else rd(F(f(v, lam))) for v in x]
        if p.get("standardize", True):
            tf = [F(rd(F(f(v, lam)))) for v in fit]
            mu = sum(tf) / len(tf)
            var = sum((v - mu) ** 2 for v in tf) / len(tf)
            mu_d, sd = F(rd(mu)), F(rd(F_sqrt(var)))
            sd = sd or F(1)
            t = [None if v is None else rd((F(v) - mu_d) / sd) for v in t]
        put(d, c, t)
    return d


def box_cox(df, cols, p, train=None, **_):
    return _power(df, cols, p, train, "box_cox"), range(len(df))


def yeo_johnson(df, cols, p, train=None, **_):
    return _power(df, cols, p, train, "yeo_johnson"), range(len(df))


def pca_features(df, cols, p, train=None, **_):
    from sklearn.decomposition import PCA

    tr = _train(df, train)
    order = [c for c in df.columns if c in cols]
    X = df[order].to_numpy(dtype=float)
    Xt = X[tr]
    Xt = Xt[~np.isnan(Xt).any(axis=1)]
    nc = p["k"] if p.get("mode", "integer") == "integer" else float(p["fraction"])
    m = PCA(n_components=nc, whiten=bool(p.get("whiten")), svd_solver="full").fit(Xt)
    ok = ~np.isnan(X).any(axis=1)
    S = np.full((len(X), m.n_components_), np.nan)
    S[ok] = m.transform(X[ok])
    d = df.copy() if p.get("keepOriginal") else df.drop(columns=order)
    for k in range(m.n_components_):
        d[f'{p.get("prefix", "PC")}{k + 1}'] = S[:, k]
    return d, range(len(d))


def variance_threshold(df, cols, p, train=None, **_):
    tr = _train(df, train)
    drop = []
    for c in cols:
        v = [F(x) for x in _fit_values(df, c, tr)]
        mu = sum(v) / len(v)
        if not sum((x - mu) ** 2 for x in v) / len(v) > F(repr(float(p.get("threshold", 0)))):
            drop.append(c)
    d = df.drop(columns=drop)
    return d, range(len(d))


# ---------------------------------------------------------------- structure, combine, reshape (batch 2)


def _cellv(v):
    return None if not _num(v) else v


def _row(df, i):
    return {c: _cellv(df[c].iloc[i]) for c in df.columns}


def _skey(v):
    from ops import js_str

    return None if v is None else (v if isinstance(v, str) else "n:" + js_str(v))


def drop_columns(df, cols, p, **_):
    d = df.drop(columns=cols)
    return d, range(len(d))


def drop_column_by_index(df, cols, p, **_):
    d = df.drop(columns=df.columns[p["index"] - 1])
    return d, range(len(d))


def drop_duplicates(df, cols, p, train=None, **_):
    """pandas drop_duplicates(subset, keep) on the TRAINING rows; other rows kept (training-only step)."""
    tr = set(_train(df, train))
    groups = {}
    for i in range(len(df)):
        if i in tr:
            groups.setdefault(tuple(_skey(_cellv(df[c].iloc[i])) for c in cols), []).append(i)
    keep = set()
    for g in groups.values():
        if p["keep"] == "first":
            keep.add(g[0])
        elif p["keep"] == "last":
            keep.add(g[-1])
        elif len(g) == 1:
            keep.add(g[0])
    rows = [i for i in range(len(df)) if i in keep or i not in tr]
    return df.iloc[rows].reset_index(drop=True), rows


def sample_rows(df, cols, p, train=None, **_):
    """Summary of a random sample (the rows depend on the generator): sampled training rows
    (count, or round-half-up(fraction · training rows)), other rows kept, no repeat without replacement."""
    tr = _train(df, train)
    n_tr = len(tr)
    size = lambda n: p["count"] if p.get("mode") == "count" else math.floor(F(repr(float(p["fraction"]))) * n + F(1, 2))  # noqa: E731
    if p.get("stratifyBy"):
        # groupby().sample(): the count, or the fraction, applies within every group (missing = a group).
        g = p["stratifyBy"]
        counts = {}
        for i in tr:
            v = _cellv(df[g].iloc[i])
            counts[_skey(v) if v is not None else "\u0000"] = counts.get(_skey(v) if v is not None else "\u0000", 0) + 1
        per = {k: size(n) for k, n in counts.items()}
    else:
        per = {"all": size(n_tr)}
    k = sum(per.values())
    strata = "|".join(f"{a}:{per[a]}" for a in sorted(per))
    return pd.DataFrame({"sampled": [float(k)], "others": [float(len(df) - n_tr)], "others_intact": [1.0], "no_repeat": [1.0], "from_input": [1.0], "strata": [strata], "zero_weight_drawn": [0.0]}), []


def _eval(expr, r):
    return eval(expr, {"math": math, "None": None}, {"r": r})  # the test's own expression (trusted)


def expression(df, cols, p, ref=None, **_):
    vals = []
    for i in range(len(df)):
        v = _eval(ref, _row(df, i))
        vals.append(None if v is None or (isinstance(v, float) and not math.isfinite(v)) else float(v))
    d = df.copy()
    d[p.get("name", "new_feature")] = pd.Series(vals, dtype="float64")
    return d, range(len(d))


def filter_rows(df, cols, p, ref=None, **_):
    keep = []
    for i in range(len(df)):
        v = _eval(ref, _row(df, i))
        if v is None:
            if p.get("missing", "drop") == "keep":
                keep.append(i)
        elif v:
            keep.append(i)
    return df.iloc[keep].reset_index(drop=True), keep


def _other(others, k):
    return frame(others[k])


def concat_rows(df, cols, p, others=None, corpus=None, **_):
    parts = [(corpus or "inline", df)] + [(k, _other(others, k)) for k in p["others"]]
    if p.get("columns", "union") == "union":
        names = []
        for _, x in parts:
            names += [c for c in x.columns if c not in names]
    else:
        names = [c for c in df.columns if all(c in x.columns for _, x in parts)]
    out = {c: [] for c in names}
    src = []
    for k, x in parts:
        for i in range(len(x)):
            for c in names:
                out[c].append(_cellv(x[c].iloc[i]) if c in x.columns else None)
            src.append(k)
    d = pd.DataFrame({c: pd.Series(v, dtype="float64" if all(e is None or isinstance(e, (int, float)) for e in v) else object) for c, v in out.items()})
    if p.get("sourceColumn"):
        d[p["sourceColumn"]] = src
    return d, list(range(len(df))) + [-1] * (len(d) - len(df))


def join(df, cols, p, others=None, **_):
    """SpinoML's documented order: this dataset's rows in order, each followed by its matches (right join:
    the other dataset's order; full: then the unmatched other rows). One key column when the key names are
    equal; a right-only row fills this dataset's key columns with its key. Colliding names get the suffix."""
    o = _other(others, p["other"])
    how, lk, rk, suf = p["how"], p.get("leftKeys") or [], p.get("rightKeys") or [], p.get("suffix", "_right")
    same = {r for l, r in zip(lk, rk) if l == r}
    rcols = [c for c in o.columns if c not in same]
    rname = {c: (c + suf if c in df.columns else c) for c in rcols}
    names = list(df.columns) + [rname[c] for c in rcols]
    L = [_row(df, i) for i in range(len(df))]
    R = [_row(o, j) for j in range(len(o))]
    key = lambda row, ks: tuple(_skey(row[k]) for k in ks)
    match = lambda i, j: how == "cross" or key(L[i], lk) == key(R[j], rk)
    out, rows, emitted = [], [], set()

    def emit_(i, j):
        rec = {c: (L[i][c] if i is not None else None) for c in df.columns}
        if i is None:
            for l, r in zip(lk, rk):
                rec[l] = R[j][r]
        for c in rcols:
            rec[rname[c]] = R[j][c] if j is not None else None
        out.append(rec)
        rows.append(i if i is not None and i not in emitted else -1)  # a repeated row gets a new id
        if i is not None:
            emitted.add(i)

    if how == "right":
        for j in range(len(R)):
            ms = [i for i in range(len(L)) if match(i, j)]
            for i in ms or [None]:
                emit_(i, j)
    elif how in ("semi", "anti"):
        for i in range(len(L)):
            if any(match(i, j) for j in range(len(R))) == (how == "semi"):
                out.append(dict(L[i]))
                rows.append(i)
        names = list(df.columns)
    else:
        used = set()
        for i in range(len(L)):
            ms = [j for j in range(len(R)) if match(i, j)]
            used.update(ms)
            if ms:
                for j in ms:
                    emit_(i, j)
            elif how in ("left", "full"):
                emit_(i, None)
        if how == "full":
            for j in range(len(R)):
                if j not in used:
                    emit_(None, j)
    d = pd.DataFrame({c: pd.Series([r[c] for r in out], dtype="float64" if all(r[c] is None or isinstance(r[c], (int, float)) for r in out) else object) for c in names})
    return d, rows


def row_set_operation(df, cols, p, others=None, **_):
    o = _other(others, p["other"])[list(df.columns)]
    key = lambda x, i: tuple(_skey(_cellv(x[c].iloc[i])) for c in df.columns)
    ko = {key(o, j) for j in range(len(o))}
    seen, rows, extra = set(), [], []
    op = p["operation"]
    for i in range(len(df)):
        k = key(df, i)
        if op == "difference":
            if k not in ko:
                rows.append(i)  # every row absent from the other dataset, repeats included
            continue
        if k in seen:
            continue
        seen.add(k)
        if op == "union" or k in ko:
            rows.append(i)
    if op == "union":
        for j in range(len(o)):
            k = key(o, j)
            if k not in seen:
                seen.add(k)
                extra.append(j)
    d = pd.concat([df.iloc[rows], o.iloc[extra]]).reset_index(drop=True)
    return d, rows + [-1] * len(extra)


def _stat(vals, st, q=0.5):
    """Exact group statistics over the present values (pandas: sum of nothing = 0; std / var ddof 1)."""
    v = [F(x) for x in vals]
    n = len(v)
    if st == "count":
        return float(n)
    if st == "sum":
        return rd(sum(v)) if n else 0.0
    if n == 0 or (st in ("std", "var") and n < 2):
        return None
    sv = sorted(v)
    mu = sum(v) / n
    return {"mean": lambda: rd(mu), "median": lambda: rd(_median(sv)), "min": lambda: rd(sv[0]), "max": lambda: rd(sv[-1]), "var": lambda: rd(sum((x - mu) ** 2 for x in v) / (n - 1)), "std": lambda: rd(F_sqrt(sum((x - mu) ** 2 for x in v) / (n - 1))), "quantile": lambda: rd(_quantile(sv, q))}[st]()


def group_by(df, cols, p, **_):
    keys = p["keys"]
    groups = {}
    for i in range(len(df)):
        k = tuple(_cellv(df[c].iloc[i]) for c in keys)
        if any(x is None for x in k):
            continue  # rows with a missing key are dropped
        groups.setdefault(tuple(_skey(x) for x in k), (k, []))[1].append(i)
    out = {c: [g[0][n] for g in groups.values()] for n, c in enumerate(keys)}
    for c in cols:
        for a in p["aggregations"]:
            col = []
            for _, rows in groups.values():
                present = [df[c].iloc[i] for i in rows if _num(df[c].iloc[i])]
                if a in ("first", "last"):
                    col.append(_cellv(present[0 if a == "first" else -1]) if present else None)
                elif a == "nunique":
                    col.append(float(len({_skey(x) for x in present})))
                elif a == "mode":
                    cnt = {}
                    for x in present:
                        cnt[_skey(x)] = (cnt.get(_skey(x), (0, x))[0] + 1, x)
                    best = sorted(cnt.values(), key=lambda t: (-t[0], t[1]))
                    col.append(best[0][1] if best else None)
                else:
                    col.append(_stat(present, a, p.get("q", 0.5)))
            out[f"{c}_{a}"] = col
    d = pd.DataFrame({k: pd.Series(v, dtype="float64" if all(e is None or isinstance(e, (int, float)) for e in v) else object) for k, v in out.items()})
    return d, [-1] * len(d)


def _group_extra(vals, st, q):
    """transform(first / last / nunique / mode / quantile) over the present training values, in row order."""
    if st == "nunique":
        return float(len({float(v) for v in vals}))
    if not vals:
        return None
    if st == "first":
        return float(vals[0])
    if st == "last":
        return float(vals[-1])
    if st == "mode":
        s = pd.Series([float(v) for v in vals]).mode()
        return float(s.min())
    return rd(_quantile(sorted(F(v) for v in vals), q))


def group_stats(df, cols, p, train=None, **_):
    tr = _train(df, train)
    g = p["groupBy"]
    d = df.copy()
    for c in cols:
        by = {}
        for i in tr:
            kv = _cellv(df[g].iloc[i])
            if kv is not None:  # a group seen in training, even with only missing values (count 0, sum 0)
                by.setdefault(_skey(kv), [])
                if _num(df[c].iloc[i]):
                    by[_skey(kv)].append(df[c].iloc[i])
        st = p.get("stat", "mean")
        stat = {k: _group_extra(v, st, p.get("q", 0.5)) if st in ("first", "last", "nunique", "mode", "quantile") else _stat(v, st) for k, v in by.items()}
        vals = []
        for i in range(len(df)):
            kv = _cellv(df[g].iloc[i])
            vals.append(None if kv is None else stat.get(_skey(kv)))
        d = insert_after(d, c, {f'{c}_{p.get("stat", "mean")}_by_{g}': pd.Series(vals, dtype="float64")})
    return d, range(len(d))


def pivot_wider(df, cols, p, **_):
    idx, cf, vf = p["index"], p["columnsFrom"], p["valuesFrom"]
    from ops import js_str

    rows, colv = {}, []
    for i in range(len(df)):
        k = tuple(_skey(_cellv(df[c].iloc[i])) for c in idx)
        rows.setdefault(k, ([_cellv(df[c].iloc[i]) for c in idx], {}))
        cv = _cellv(df[cf].iloc[i])
        name = cv if isinstance(cv, str) else js_str(cv)
        if name not in colv:
            colv.append(name)
        rows[k][1].setdefault(name, []).append(_cellv(df[vf].iloc[i]))
    agg = p.get("aggregation") or "none"
    fill = p.get("fillValue")

    def cell(vals):
        if agg == "none":
            if len(vals) > 1:
                raise ValueError("duplicate index / column pair")
            return vals[0]
        present = [v for v in vals if v is not None]
        if agg in ("first", "last"):
            v = (present[0] if agg == "first" else present[-1]) if present else None
        elif agg == "count":
            v = float(len(present))
        else:
            v = _stat(present, agg)  # sum of nothing = 0; mean / median / min / max of nothing: missing
        return fill if v is None and fill is not None else v

    out = {c: [r[0][n] for r in rows.values()] for n, c in enumerate(idx)}
    for name in colv:
        out[name] = [cell(r[1][name]) if name in r[1] else (fill if agg != "none" else None) for r in rows.values()]
    d = pd.DataFrame({k: pd.Series(v, dtype="float64" if all(e is None or isinstance(e, (int, float)) for e in v) else object) for k, v in out.items()})
    return d, [-1] * len(d)


def melt_longer(df, cols, p, **_):
    ids = p.get("idVars") or []
    out = {c: [] for c in ids}
    var, val = p.get("varName", "variable"), p.get("valueName", "value")
    out[var], out[val] = [], []
    for i in range(len(df)):
        for c in [c for c in df.columns if c in cols]:
            for k in ids:
                out[k].append(_cellv(df[k].iloc[i]))
            out[var].append(c)
            out[val].append(_cellv(df[c].iloc[i]))
    d = pd.DataFrame({k: pd.Series(v, dtype="float64" if all(e is None or isinstance(e, (int, float)) for e in v) else object) for k, v in out.items()})
    return d, [-1] * len(d)


# ---------------------------------------------------------------- missing values, outliers, encodings (batch 3)


def _parse_num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def _is_text(df, c):
    return any(isinstance(v, str) for v in df[c])


def impute_simple(df, cols, p, train=None, **_):
    """sklearn.impute.SimpleImputer on the training rows (exact mean / median; most frequent: ties → smallest)."""
    tr = _train(df, train)
    d = df.copy()
    for c in cols:
        text = _is_text(df, c)
        fit = [df[c].iloc[i] for i in tr if _num(df[c].iloc[i])]
        st = p.get("strategy", "mean")
        if st == "constant":
            fill = p.get("fillValue", "0") if text else _parse_num(p.get("fillValue", "0"))
        elif st == "most_frequent":
            cnt = {}
            for v in fit:
                cnt[v] = cnt.get(v, 0) + 1
            fill = sorted(cnt.items(), key=lambda t: (-t[1], t[0]))[0][0]
        else:
            fill = rd(sum(map(F, fit)) / len(fit)) if st == "mean" else rd(_median(sorted(map(F, fit))))
        miss = [not _num(v) for v in df[c]]
        vals = [fill if m else _cellv(v) for v, m in zip(df[c], miss)]
        d[c] = pd.Series(vals, dtype=object if text else "float64")
        if p.get("addIndicator"):
            d = insert_after(d, c, {f"{c}_missing": pd.Series([1.0 if m else 0.0 for m in miss], dtype="float64")})
    return d, range(len(d))


def impute_knn(df, cols, p, train=None, **_):
    """KNNImputer(metric='nan_euclidean') exactly: d² = p / n_common · Σ_common (x − y)² in fractions, the
    k nearest training rows that have the value (exact ties → lower row index; scikit-learn's float
    distances break near-ties by rounding, and argpartition has no tie order), uniform or 1 / d weights
    (a zero distance takes all the weight), no donor → the training column mean."""
    tr = _train(df, train)
    order = [c for c in df.columns if c in cols]
    X = [[None if not _num(v) else F(v) for v in df[c]] for c in order]
    rows = [[X[k][i] for k in range(len(order))] for i in range(len(df))]
    pdim = len(order)
    out = [list(x) for x in X]
    for j, c in enumerate(order):
        present = [rows[i][j] for i in tr if rows[i][j] is not None]
        mean = sum(present) / len(present) if present else None
        donors = [i for i in tr if rows[i][j] is not None]
        for i in range(len(df)):
            if rows[i][j] is not None:
                continue
            cand = []
            for q in donors:
                com = [(a - b) ** 2 for a, b in zip(rows[i], rows[q]) if a is not None and b is not None]
                if com:
                    cand.append((F(pdim, len(com)) * sum(com), q))
            cand.sort()
            near = cand[: p.get("k", 5)]
            if not near:
                out[j][i] = mean
            elif p.get("weights", "uniform") == "distance":
                zero = [q for d2, q in near if d2 == 0]
                if zero:
                    out[j][i] = sum(rows[q][j] for q in zero) / len(zero)
                else:
                    w = [(F(1) / F_sqrt(d2), q) for d2, q in near]
                    out[j][i] = sum(wt * rows[q][j] for wt, q in w) / sum(wt for wt, _q in w)
            else:
                out[j][i] = sum(rows[q][j] for _d, q in near) / len(near)
    d = df.copy()
    for j, c in enumerate(order):
        put(d, c, [None if v is None else rd(v) for v in out[j]])
    return d, range(len(d))


def impute_iterative(df, cols, p, train=None, **_):
    import warnings

    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer
    from sklearn.linear_model import Ridge

    tr = _train(df, train)
    order = [c for c in df.columns if c in cols]
    X = df[order].to_numpy(dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = IterativeImputer(estimator=Ridge(alpha=p.get("alpha", 1.0)), max_iter=p.get("maxIter", 10), tol=0.0, imputation_order={"ascending": "ascending", "descending": "descending", "roman": "roman"}[p.get("order", "ascending")], initial_strategy="mean", sample_posterior=False).fit(X[tr])
        Y = m.transform(X)
    d = df.copy()
    for k, c in enumerate(order):
        d[c] = Y[:, k]
    return d, range(len(d))


def impute_group(df, cols, p, train=None, **_):
    tr = _train(df, train)
    g = p["groupBy"]
    st = p.get("strategy", "mean")

    def stat(vals):
        if not vals:
            return None
        if st == "most_frequent":
            cnt = {}
            for v in vals:
                cnt[v] = cnt.get(v, 0) + 1
            return sorted(cnt.items(), key=lambda t: (-t[1], t[0]))[0][0]
        f = sorted(map(F, vals))
        return rd(sum(f) / len(f)) if st == "mean" else rd(_median(f))

    d = df.copy()
    for c in cols:
        by, allv = {}, []
        for i in tr:
            v = df[c].iloc[i]
            if _num(v):
                allv.append(v)
                kv = _cellv(df[g].iloc[i])
                if kv is not None:
                    by.setdefault(_skey(kv), []).append(v)
        overall = stat(allv)
        fills = {k: stat(v) for k, v in by.items()}
        vals = []
        for i in range(len(df)):
            v = df[c].iloc[i]
            if _num(v):
                vals.append(_cellv(v))
            else:
                kv = _cellv(df[g].iloc[i])
                f = fills.get(_skey(kv)) if kv is not None else None
                vals.append(overall if f is None else f)
        d[c] = pd.Series(vals, dtype=object if _is_text(df, c) else "float64")
    return d, range(len(d))


def _bounds(vals, p):
    """The documented bounds (exact), as fractions: (lo, hi); None when there is no spread."""
    sv = sorted(F(v) for v in vals)
    m = p["method"]
    if m == "z":
        if len(sv) < 2:
            return None
        mu = sum(sv) / len(sv)
        s = F_sqrt(sum((v - mu) ** 2 for v in sv) / (len(sv) - 1))
        if s == 0:
            return None
        t = F(p["zThreshold"])
        return (mu - t * s, mu + t * s)
    if m == "mod_z":
        med = _median(sv)
        mad = _median(sorted(abs(v - med) for v in sv))
        if mad == 0:
            return None
        w = F(p["modZThreshold"]) * mad / F(0.6745)
        return (med - w, med + w)
    if m == "iqr":
        q1, q3 = _quantile(sv, 0.25), _quantile(sv, 0.75)
        k = F(p["iqrMultiplier"]) * (q3 - q1)
        return (q1 - k, q3 + k)
    return (_quantile(sv, p["percentileLow"]), _quantile(sv, p["percentileHigh"]))


def outliers(df, cols, p, train=None, **_):
    from ops import _outlier_rule

    tr = _train(df, train)
    d = df.copy()
    act = p.get("action", "cap")
    for c in cols:
        fit = _fit_values(df, c, tr)
        rule = _outlier_rule(fit, p)
        x = numeric(df, c)
        flag = [v is not None and rule(v) for v in x]
        if act == "flag":
            d = insert_after(d, c, {f"{c}_outlier": pd.Series([1.0 if f else 0.0 for f in flag], dtype="float64")})
            continue
        if act == "set_missing":
            put(d, c, [None if f else v for v, f in zip(x, flag)])
        elif act == "replace_median":
            med = rd(_median(sorted(map(F, fit))))
            put(d, c, [med if f else v for v, f in zip(x, flag)])
        else:
            b = _bounds(fit, p)
            lo, hi = (rd(b[0]), rd(b[1])) if b else (None, None)
            put(d, c, [None if v is None else (v if not f else (lo if v < lo else hi)) for v, f in zip(x, flag)])
    return d, range(len(d))


def outliers_multivariate(df, cols, p, train=None, **_):
    """LOF (training rows: their LOF; other rows: novelty LOF against the training rows), flagged above 1.5
    or by scikit-learn's contamination offset. Mahalanobis: squared distance with the training covariance,
    flagged above χ²_p(q). Rows with a missing cell: missing."""
    from scipy.stats import chi2
    from sklearn.covariance import EmpiricalCovariance
    from sklearn.neighbors import LocalOutlierFactor

    tr = _train(df, train)
    order = [c for c in df.columns if c in cols]
    X = df[order].to_numpy(dtype=float)
    ok = ~np.isnan(X).any(axis=1)
    trs = [i for i in tr if ok[i]]
    score = np.full(len(X), np.nan)
    flag = np.full(len(X), np.nan)
    if p["method"] == "lof":
        # scikit-learn's LOF (exactly k neighbours, reachability, lrd = 1 / (mean reach + 1e-10), novelty
        # scoring of non-training rows, contamination offset = linear percentile of −LOF) with SpinoML's tie
        # rule: tied neighbours → lower row index (scikit-learn's choice among ties is unspecified).
        k = min(p["nNeighbors"], len(trs) - 1)
        T = [X[i] for i in trs]

        def dist(a, b):
            acc = 0.0
            for u, v in zip(a, b):
                acc += (u - v) * (u - v)
            return math.sqrt(acc)

        def knn(q, self_idx):
            ds = sorted((dist(q, T[r]), r) for r in range(len(T)) if r != self_idx)
            return ds[:k]

        nbs = [knn(T[r], r) for r in range(len(T))]
        kdist = [nb[-1][0] for nb in nbs]

        def lrd_of(nb):
            return 1.0 / (sum(max(kdist[r], d) for d, r in nb) / len(nb) + 1e-10)

        lrd = [lrd_of(nb) for nb in nbs]
        lof_tr = {trs[r]: sum(lrd[q] for _d, q in nbs[r]) / len(nbs[r]) / lrd[r] for r in range(len(T))}
        cont = p.get("contamination")
        offset = None if cont is None else float(np.percentile([-v for v in lof_tr.values()], 100 * cont))
        for i in range(len(X)):
            if not ok[i]:
                continue
            if i in lof_tr:
                v = lof_tr[i]
            else:
                nb = sorted((dist(X[i], T[r]), r) for r in range(len(T)))[: min(p["nNeighbors"], len(T))]
                v = sum(lrd[q] for _d, q in nb) / len(nb) / lrd_of(nb)
            score[i] = v
            flag[i] = float(v > 1.5) if offset is None else float(-v < offset)
    else:
        m = EmpiricalCovariance().fit(X[trs])
        t = chi2.ppf(p["chi2Quantile"], len(order))
        score[ok] = m.mahalanobis(X[ok])
        flag[ok] = (score[ok] > t).astype(float)
    d = df.copy()
    out = p.get("output", "flag")
    if out in ("flag", "both"):
        d["outlier"] = flag
    if out in ("score", "both"):
        d["outlier_score"] = score
    return d, range(len(d))


def _cats_sorted(vals):
    return sorted(set(vals))


def one_hot(df, cols, p, train=None, **_):
    """sklearn.preprocessing.OneHotEncoder semantics: categories in code-point order; drop first / if_binary;
    infrequent categories (min_frequency) and, with handle_unknown='infrequent', unknown ones → <col>_infrequent
    (last); missing → <col>_nan (indicator), all zeros (ignore)."""
    tr = _train(df, train)
    d = df.copy()
    for c in cols:
        x = [None if not _num(v) else _skey(v) if not isinstance(v, str) else v for v in df[c]]
        label = {(_skey(v) if not isinstance(v, str) else v): (v if isinstance(v, str) else __import__("ops").js_str(v)) for v in df[c] if _num(v)}
        fit = [x[i] for i in tr if x[i] is not None]
        cnt = {}
        for v in fit:
            cnt[v] = cnt.get(v, 0) + 1
        cats = sorted(cnt, key=lambda k: label[k])
        mf = p.get("minFrequency")
        infreq = [k for k in cats if mf is not None and cnt[k] < mf]
        freq = [k for k in cats if k not in infreq]
        if p.get("drop") == "first" and freq:
            freq = freq[1:]
        elif p.get("drop") == "if_binary" and len(freq) == 2 and not infreq:
            freq = freq[1:]
        has_missing = any(x[i] is None for i in tr) and p.get("missing", "indicator") == "indicator"
        new = {}
        for k in freq:
            new[f"{c}_{label[k]}"] = [None if False else (1.0 if v == k else 0.0) for v in x]
        unknown_to_infreq = p.get("handleUnknown") == "infrequent"
        if infreq or (unknown_to_infreq and mf is not None):
            if infreq:
                new[f"{c}_infrequent"] = [1.0 if (v in infreq or (unknown_to_infreq and v is not None and v not in cnt)) else 0.0 for v in x]
        if has_missing:
            new[f"{c}_nan"] = [1.0 if v is None else 0.0 for v in x]
        d = insert_after(d, c, {k: pd.Series(v, dtype="float64") for k, v in new.items()}).drop(columns=c)
    return d, range(len(d))


def encode_ordinal(df, cols, p, train=None, **_):
    tr = _train(df, train)
    d = df.copy()
    for c in cols:
        x = [None if not _num(v) else (v if isinstance(v, str) else __import__("ops").js_str(v)) for v in df[c]]
        fit = [x[i] for i in tr if x[i] is not None]
        if p.get("order", "lexical") == "custom":
            cats = list(p["categories"])
        elif p.get("order") == "appearance":
            cats = list(dict.fromkeys(fit))
        else:
            cats = sorted(set(fit))
        pos = {k: float(i) for i, k in enumerate(cats)}
        if p.get("handleUnknown", "error") == "error" and any(v is not None and v not in pos for v in x):
            raise ValueError("unknown category")
        put(d, c, [None if v is None else pos.get(v) for v in x])
    return d, range(len(d))


def target_encode(df, cols, p, roles=None, train=None, **_):
    """Rows outside the training partition (the test rows the case compares): sklearn.preprocessing.TargetEncoder
    fitted on the training rows (smooth: 'auto' or m); training rows get out-of-fold values (random folds)."""
    from sklearn.preprocessing import TargetEncoder

    tr = _train(df, train)
    target = next(c for c in df.columns if (roles or {}).get(c) == "target")
    y = df[target].to_numpy(dtype=float)
    d = df.copy()
    for c in cols:
        x = np.array([str(v) for v in df[c]], dtype=object).reshape(-1, 1)
        sm = p.get("smooth")
        e = TargetEncoder(smooth="auto" if sm is None else float(sm), target_type="continuous", cv=2).fit(x[tr], y[tr])
        d[c] = e.transform(x).ravel()
    return d, range(len(d))


def text_match(df, cols, p, **_):
    import re

    d = df.copy()
    cs = p.get("caseSensitive", False)
    norm = (lambda s: s) if cs else (lambda s: s.lower())
    mode, val, vals = p.get("mode", "contains"), p.get("value", ""), p.get("values") or []
    for c in cols:
        out = []
        for v in df[c]:
            if not isinstance(v, str):
                out.append(None)
                continue
            s = norm(v)
            r = {"equals": lambda: s == norm(val), "in_list": lambda: s in [norm(w) for w in vals], "prefix": lambda: s.startswith(norm(val)), "suffix": lambda: s.endswith(norm(val)), "contains": lambda: norm(val) in s, "regex": lambda: re.search(val, v, 0 if cs else re.IGNORECASE) is not None}[mode]()
            out.append(1.0 if r else 0.0)
        d = insert_after(d, c, {f"{c}_match": pd.Series(out, dtype="float64")})
    return d, range(len(d))


# ---------------------------------------------------------------- dates and time series


def _instant(s):
    """(epoch ms as a fraction, local datetime) of an ISO date / datetime (no offset → UTC)."""
    import datetime as dt

    if s is None:
        return None
    t = dt.datetime.fromisoformat(s.replace("Z", "+00:00")) if "T" in s else dt.datetime.fromisoformat(s + "T00:00:00")
    local = t.replace(tzinfo=None)
    off = t.utcoffset() if t.tzinfo else dt.timedelta(0)
    epoch = dt.datetime(1970, 1, 1)
    ms = F((local - epoch - off) // dt.timedelta(microseconds=1), 1000)
    return ms, local


def date_parts(df, cols, p, **_):
    import calendar

    d = df.copy()
    for c in cols:
        loc = [None if not isinstance(v, str) else _instant(v)[1] for v in df[c]]
        new = {}
        for part in p.get("parts", []):
            f = {"year": lambda t: t.year, "quarter": lambda t: (t.month - 1) // 3 + 1, "month": lambda t: t.month, "day": lambda t: t.day, "dayofweek": lambda t: t.weekday(), "dayofyear": lambda t: t.timetuple().tm_yday, "weekofyear": lambda t: t.isocalendar()[1], "hour": lambda t: t.hour, "minute": lambda t: t.minute, "second": lambda t: t.second, "is_weekend": lambda t: int(t.weekday() >= 5), "is_month_start": lambda t: int(t.day == 1), "is_month_end": lambda t: int(t.day == calendar.monthrange(t.year, t.month)[1]), "is_quarter_start": lambda t: int(t.day == 1 and t.month in (1, 4, 7, 10)), "is_quarter_end": lambda t: int(t.month in (3, 6, 9, 12) and t.day == calendar.monthrange(t.year, t.month)[1]), "is_year_start": lambda t: int(t.month == 1 and t.day == 1), "is_year_end": lambda t: int(t.month == 12 and t.day == 31), "day_name": lambda t: pd.Timestamp(t).day_name(), "month_name": lambda t: pd.Timestamp(t).month_name()}[part]
            if part in ("day_name", "month_name"):
                new[f"{c}_{part}"] = pd.Series([None if t is None else f(t) for t in loc], dtype=object)
                continue
            new[f"{c}_{part}"] = pd.Series([None if t is None else float(f(t)) for t in loc], dtype="float64")
        d = insert_after(d, c, new)
        if p.get("dropOriginal"):
            d = d.drop(columns=c)
    return d, range(len(d))


def date_difference(df, cols, p, **_):
    unit = {"days": 86400000, "hours": 3600000, "minutes": 60000, "seconds": 1000}[p.get("unit", "days")]
    d = df.copy()
    for c in cols:
        if p.get("other"):
            other = [None if not isinstance(v, str) else _instant(v)[0] for v in df[p["other"]]]
            name = f'{c}_minus_{p["other"]}_{p.get("unit", "days")}'
        else:
            ref = _instant(p["reference"])[0]
            other = [ref] * len(df)
            name = f'{c}_minus_ref_{p.get("unit", "days")}'
        a = [None if not isinstance(v, str) else _instant(v)[0] for v in df[c]]
        d = insert_after(d, c, {name: pd.Series([None if x is None or y is None else rd((x - y) / unit) for x, y in zip(a, other)], dtype="float64")})
    return d, range(len(d))


def _groups(df, g):
    """Row indices per group in row order (no groupBy: one group); a missing key → its own singleton."""
    if not g:
        return [list(range(len(df)))]
    out = {}
    for i in range(len(df)):
        kv = _cellv(df[g].iloc[i])
        out.setdefault(_skey(kv) if kv is not None else f"\u0000{i}", []).append(i)
    return list(out.values())


def lag(df, cols, p, **_):
    k = p.get("periods", 1)
    d = df.copy()
    for c in cols:
        x = numeric(df, c)
        out = [None] * len(df)
        for rows in _groups(df, p.get("groupBy")):
            for t, i in enumerate(rows):
                s = t - k
                out[i] = x[rows[s]] if 0 <= s < len(rows) else None
        d = insert_after(d, c, {f"{c}_lag{k}" if k >= 0 else f"{c}_lead{-k}": pd.Series(out, dtype="float64")})
    return d, range(len(d))


def diff(df, cols, p, **_):
    k = p.get("periods", 1)
    pct = p.get("mode", "diff") == "pct_change"
    d = df.copy()
    for c in cols:
        x = numeric(df, c)
        out = [None] * len(df)
        for rows in _groups(df, p.get("groupBy")):
            for t, i in enumerate(rows):
                s = t - k
                if not 0 <= s < len(rows) or x[i] is None or x[rows[s]] is None:
                    continue
                a, b = F(x[i]), F(x[rows[s]])
                out[i] = (None if b == 0 else rd(a / b - 1)) if pct else rd(a - b)
        d = insert_after(d, c, {f"{c}_{'pct' if pct else 'diff'}{k}": pd.Series(out, dtype="float64")})
    return d, range(len(d))


def rolling(df, cols, p, **_):
    w, st = p.get("window", 3), p.get("stat", "mean")
    mp = p.get("minPeriods") or w
    left = p.get("closed", "right") == "left"
    d = df.copy()
    for c in cols:
        x = numeric(df, c)
        out = [None] * len(df)
        for rows in _groups(df, p.get("groupBy")):
            for t, i in enumerate(rows):
                lo, hi = (t - w, t) if left else (t - w + 1, t + 1)
                win = [x[rows[j]] for j in range(max(lo, 0), hi) if x[rows[j]] is not None]
                # pandas: count needs min_periods rows in the window (present or not).
                if (hi - max(lo, 0) if st == "count" else len(win)) < mp:
                    continue
                out[i] = _stat(win, st, p.get("q", 0.5)) if st != "sum" else rd(sum(map(F, win)))
        d = insert_after(d, c, {f"{c}_roll{w}_{st}" + ("_prev" if left else ""): pd.Series(out, dtype="float64")})
    return d, range(len(d))


def cumulative(df, cols, p, **_):
    st = p.get("stat", "sum")
    d = df.copy()
    for c in cols:
        x = numeric(df, c)
        out = [None] * len(df)
        for rows in _groups(df, p.get("groupBy")):
            seen = []
            for i in rows:
                if x[i] is None:
                    continue  # missing stays missing (pandas cumsum); later rows continue from the present values
                seen.append(F(x[i]))
                if st in ("count", "std", "var", "median"):
                    out[i] = _stat(seen, st)  # expanding().<stat>() on the present values, missing rows kept missing
                elif st == "prod":
                    prod = F(1)
                    for v in seen:
                        prod *= v
                    out[i] = rd(prod)
                else:
                    out[i] = rd({"sum": lambda: sum(seen), "mean": lambda: sum(seen) / len(seen), "min": lambda: min(seen), "max": lambda: max(seen)}[st]())
        d = insert_after(d, c, {f"{c}_cum{st}": pd.Series(out, dtype="float64")})
    return d, range(len(d))


# ---------------------------------------------------------------- selection, resampling


def _target(df, roles):
    return next(c for c in df.columns if (roles or {}).get(c) == "target")


def select_univariate(df, cols, p, roles=None, train=None, **_):
    from sklearn import feature_selection as fs

    tr = _train(df, train)
    t = _target(df, roles)
    feats = [c for c in df.columns if c in cols]
    X = df.iloc[tr][feats].to_numpy(dtype=float)
    yv = df.iloc[tr][t]
    score = p.get("score", "f_regression")
    y = yv.astype(str).to_numpy() if score in ("f_classif", "chi2", "mutual_info_classif") else yv.to_numpy(dtype=float)
    func = getattr(fs, score)
    if score.startswith("mutual_info"):
        import functools

        func = functools.partial(func, n_neighbors=p.get("nNeighbors", 3), discrete_features=bool(p.get("discreteFeatures")), random_state=0)
    mode = p.get("mode", "k_best")
    sel = {"k_best": lambda: fs.SelectKBest(func, k=min(p.get("k", 10), len(feats))), "percentile": lambda: fs.SelectPercentile(func, percentile=p.get("percentile", 10)), "fpr": lambda: fs.SelectFpr(func, alpha=p.get("alpha", 0.05)), "fdr": lambda: fs.SelectFdr(func, alpha=p.get("alpha", 0.05)), "fwe": lambda: fs.SelectFwe(func, alpha=p.get("alpha", 0.05))}[mode]().fit(X, y)
    kept = {f for f, k in zip(feats, sel.get_support()) if k}
    d = df[[c for c in df.columns if c not in feats or c in kept]]
    return d, range(len(d))


def rfe(df, cols, p, roles=None, train=None, **_):
    from ops import _xy, _estimator
    from sklearn.feature_selection import RFE

    feats, X, y, classify = _xy(df, cols, roles, train)
    nf = p.get("nFeatures", 0.5)
    st = p.get("step", 1)
    sel = RFE(_estimator(p, classify), n_features_to_select=(int(nf) if nf >= 1 else nf) if nf else None, step=(int(st) if st >= 1 else st)).fit(X, y)
    kept = {f for f, k in zip(feats, sel.get_support()) if k}
    d = df[[c for c in df.columns if c not in feats or c in kept]]
    return d, range(len(d))


def rfecv(df, cols, p, roles=None, train=None, **_):
    """sklearn RFECV on the training rows: unshuffled K-fold (stratified for classification, as cv=int),
    the given scoring (auto = the estimator's score: R² or accuracy)."""
    from ops import _xy, _estimator
    from sklearn.feature_selection import RFECV
    from sklearn.model_selection import KFold, StratifiedKFold

    feats, X, y, classify = _xy(df, cols, roles, train)
    k = int(p.get("cvFolds", 5))
    cv = StratifiedKFold(k) if classify else KFold(k)
    sc = p.get("scoring", "auto")
    st = p.get("step", 1)
    sel = RFECV(_estimator(p, classify), step=(int(st) if st >= 1 else st), min_features_to_select=int(p.get("minFeatures", 1)), cv=cv, scoring=None if sc == "auto" else sc).fit(X, y)
    kept = {f for f, kk in zip(feats, sel.get_support()) if kk}
    d = df[[c for c in df.columns if c not in feats or c in kept]]
    return d, range(len(d))


def _class_counts(df, roles, rows):
    t = _target(df, roles)
    cnt = {}
    for i in rows:
        k = _skey(_cellv(df[t].iloc[i]))
        cnt[k] = cnt.get(k, 0) + 1
    return cnt


def _resample_summary(df, p, roles, train, kind):
    """Class counts after resampling the TRAINING rows (other rows untouched): under-sampling keeps at most
    int(n_min / ratio) rows per class; over-sampling (random or SMOTE) raises each class to
    int(ratio · n_max) (imbalanced-learn's float sampling_strategy, per class)."""
    tr = _train(df, train)
    cnt = _class_counts(df, roles, tr)
    r = F(repr(float(p.get("ratio", 1))))
    if kind == "under":
        cap = math.floor(F(min(cnt.values())) / r)
        after = {k: min(v, cap) for k, v in cnt.items()}
    else:
        goal = math.floor(r * max(cnt.values()))
        after = {k: max(v, goal) for k, v in cnt.items()}
    keys = sorted(after)
    others = len(df) - len(tr)
    return pd.DataFrame({**{f"class {k}": [float(after[k])] for k in keys}, "others": [float(others)], "others_intact": [1.0], "rows_valid": [1.0]}), []


def undersample(df, cols, p, roles=None, train=None, **_):
    return _resample_summary(df, p, roles, train, "under")


def oversample(df, cols, p, roles=None, train=None, **_):
    return _resample_summary(df, p, roles, train, "over")


def smote(df, cols, p, roles=None, train=None, **_):
    return _resample_summary(df, p, roles, train, "over")


OPS = {f.__name__: f for f in [scale_standard, scale_maxabs, scale_robust, normalize_rows, math_ops, log, clip, rank, cyclical_encode, polynomial_features, row_aggregate, vector_operation, binning, quantile_transform, box_cox, yeo_johnson, pca_features, variance_threshold, drop_columns, drop_column_by_index, drop_duplicates, sample_rows, expression, filter_rows, concat_rows, join, row_set_operation, group_by, group_stats, pivot_wider, melt_longer, impute_simple, impute_knn, impute_iterative, impute_group, outliers, outliers_multivariate, one_hot, encode_ordinal, target_encode, text_match, date_parts, date_difference, lag, diff, rolling, cumulative, select_univariate, rfe, rfecv, undersample, oversample, smote]}


def main():
    results = []
    for c in json.load(sys.stdin)["cases"]:
        try:
            df = corpus_frame(c["corpus"], c.get("load")) if c.get("corpus") else frame(c["data"])
            out, rows = OPS[c["op"]](df, c["columns"], c["params"], roles=c.get("roles") or {}, others=c.get("others") or {}, train=c.get("train"), types=c.get("types") or {}, ref=c.get("ref"), corpus=c.get("corpus"))
            for name, t in (c.get("types") or {}).items():
                if t == "Datetime" and name in out.columns:  # SpinoML represents a datetime by its instant (epoch ms)
                    out[name] = [None if not isinstance(v, str) else float(_instant(v)[0]) for v in out[name]]
            results.append(table(out, list(rows)))
        except Exception as e:  # reported, never hidden
            results.append({"error": f"{type(e).__name__}: {e}"})
    emit({"results": results})


if __name__ == "__main__":
    main()
