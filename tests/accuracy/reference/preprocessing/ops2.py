"""References for the operations that ops.py does not hold; same protocol as ops.py.

stdin:  {"cases": [{"op", "corpus" | "data", "types", "columns", "params", "roles", "others", "train", "ref"}]}
stdout: {"results": [{"names", "rows", "cols"} | {"error"}]}

Conventions (as SpinoML documents them):
- Fitted operations learn on the training rows ("train", or every row without a split).
- Precision: where SpinoML keeps a fitted state of doubles (μ, σ, median, quantile range…), the reference
  is the exact result of the operation on that state, correctly rounded: the state itself is the
  correctly rounded exact statistic (fractions; 80-digit decimal roots).
- New columns: inserted right after their source column (one source) or after the last selected column
  (several sources).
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


# ---------------------------------------------------------------- element-wise


def _finite(y):
    return y if y is not None and math.isfinite(y) else None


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


def _yj(x, lam):
    xd = D(float(x))
    lam = D(float(lam))
    if x >= 0:
        return (xd + 1).ln() if lam == 0 else (((lam) * (xd + 1).ln()).exp() - 1) / lam
    return -((1 - xd).ln()) if lam == 2 else -((((2 - lam) * (1 - xd).ln()).exp() - 1) / (2 - lam))


def _mle(xs):
    from scipy.optimize import brent

    xs = np.asarray(xs, dtype=float)
    s = np.sign(xs) * np.log1p(np.abs(xs))

    def nll(lam):
        pos = xs >= 0
        t = np.empty_like(xs)
        t[pos] = np.log1p(xs[pos]) if lam == 0 else np.expm1(lam * np.log1p(xs[pos])) / lam
        t[~pos] = -np.log1p(-xs[~pos]) if lam == 2 else -np.expm1((2 - lam) * np.log1p(-xs[~pos])) / (2 - lam)
        return -(-len(xs) / 2 * np.log(t.var()) + (lam - 1) * s.sum())

    return float(brent(nll, brack=(-2, 2), tol=1e-12))


def yeo_johnson(df, cols, p, train=None, **_):
    tr = _train(df, train)
    d = df.copy()
    for c in cols:
        fit = _fit_values(df, c, tr)
        lam = p.get("lambda")
        lam = _mle(fit) if lam is None else lam
        t = [None if v is None else rd(F(_yj(v, lam))) for v in numeric(df, c)]
        if p.get("standardize", True):
            tf = [F(rd(F(_yj(v, lam)))) for v in fit]
            mu = sum(tf) / len(tf)
            var = sum((v - mu) ** 2 for v in tf) / len(tf)
            mu_d, sd = F(rd(mu)), F(rd(F_sqrt(var)))
            sd = sd or F(1)
            t = [None if v is None else rd((F(v) - mu_d) / sd) for v in t]
        put(d, c, t)
    return d, range(len(d))


# ---------------------------------------------------------------- structure, combine, reshape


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


# ---------------------------------------------------------------- missing values, outliers, encodings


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


def one_hot(df, cols, p, train=None, **_):
    """sklearn.preprocessing.OneHotEncoder semantics: categories in code-point order; drop first / if_binary;
    infrequent categories (min_frequency) and, with handle_unknown='infrequent', unknown ones → <col>_infrequent
    (last); missing → <col>_missing (indicator), all zeros (ignore)."""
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
            new[f"{c}_missing"] = [1.0 if v is None else 0.0 for v in x]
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


# ---------------------------------------------------------------- selection, resampling


def _target(df, roles):
    return next(c for c in df.columns if (roles or {}).get(c) == "target")


def _class_counts(df, roles, rows):
    t = _target(df, roles)
    cnt = {}
    for i in rows:
        k = _skey(_cellv(df[t].iloc[i]))
        cnt[k] = cnt.get(k, 0) + 1
    return cnt


def smote(df, cols, p, roles=None, train=None, **_):
    """Class counts after resampling the TRAINING rows (other rows untouched): each class is raised to
    int(ratio · n_max) (imbalanced-learn's float sampling_strategy, per class)."""
    tr = _train(df, train)
    cnt = _class_counts(df, roles, tr)
    goal = math.floor(F(repr(float(p.get("ratio", 1)))) * max(cnt.values()))
    after = {k: max(v, goal) for k, v in cnt.items()}
    others = len(df) - len(tr)
    return pd.DataFrame({**{f"class {k}": [float(after[k])] for k in sorted(after)}, "others": [float(others)], "others_intact": [1.0], "rows_valid": [1.0]}), []


OPS = {f.__name__: f for f in [scale_standard, scale_robust, log, cyclical_encode, polynomial_features, binning, yeo_johnson, drop_columns, drop_duplicates, sample_rows, expression, filter_rows, concat_rows, join, group_by, group_stats, impute_simple, impute_knn, impute_group, outliers, one_hot, encode_ordinal, target_encode, text_match, date_parts, date_difference, lag, diff, rolling, smote]}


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
