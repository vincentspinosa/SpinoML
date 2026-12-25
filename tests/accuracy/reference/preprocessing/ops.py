#!/usr/bin/env python3
"""
References for SpinoML's preprocessing operations (Proving scientific accuracy §3.5), one function
per operation, computed with pandas / scikit-learn / NumPy / the standard library, following each
operation's documented definition (Documentation → Preprocess Data → the operation).

stdin:  {"cases": [{"op": id, "corpus": name | null, "load": [cols] | null, "data": {col: [...]} | null,
                    "columns": [selected], "params": {...}, "roles": {col: role}, "others": {id: data},
                    "train": [row positions] | null}]}
stdout: {"results": [{"names": [...], "rows": [input positions, −1 for new rows], "cols": {name: [...]}}
                     | {"error": "..."}]}

Conventions shared with SpinoML (not computations): new columns are named <column>_missing,
<column>_length, <column>_extract, <column>_part, as documented; numbers written as text follow
JavaScript's Number-to-String (js_str below).
"""
import json
import math
import os
import re
import sys
from decimal import ROUND_HALF_UP, Decimal

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd

from common import emit, load, number

MISSING = None


# ── Data in / out ────────────────────────────────────────────────────────


def corpus_frame(name, cols):
    _, header, rows = load(name)
    out = {}
    for c in cols or header:
        i = header.index(c)
        raw = [r[i] for r in rows]
        try:
            out[c] = [number(s) for s in raw]
        except ValueError:
            out[c] = [None if s == "" else s for s in raw]
    return pd.DataFrame(out)


def frame(data):
    out = {}
    for c, v in data.items():
        if all(x is None or isinstance(x, (int, float)) for x in v):
            out[c] = pd.Series([np.nan if x is None else float(x) for x in v], dtype=float)
        else:
            out[c] = pd.Series(v, dtype=object)
    return pd.DataFrame(out)


def is_numeric(s):
    return s.dtype.kind in "fi"


def cell(v):
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return None if math.isnan(f) else f
    if isinstance(v, (int, np.integer)):
        return float(v)
    if isinstance(v, (bool, np.bool_)):
        return 1.0 if v else 0.0
    return v


def table(df, rows):
    return {"names": [str(c) for c in df.columns], "rows": [int(r) for r in rows], "cols": {str(c): [cell(v) for v in df[c].tolist()] for c in df.columns}}


def js_str(x):
    """ECMAScript Number::toString (shortest round-trip digits, JS exponent rules)."""
    if x is None:
        return None
    x = float(x)
    if x == 0:
        return "0"
    if math.isinf(x):
        return "Infinity" if x > 0 else "-Infinity"
    sign = "-" if x < 0 else ""
    digits, exp = _shortest(abs(x))
    k, n = len(digits), exp
    if k <= n <= 21:
        return sign + digits + "0" * (n - k)
    if 0 < n <= 21:
        return sign + digits[:n] + "." + digits[n:]
    if -6 < n <= 0:
        return sign + "0." + "0" * (-n) + digits
    e = n - 1
    return sign + digits[0] + ("." + digits[1:] if k > 1 else "") + "e" + ("+" if e >= 0 else "-") + str(abs(e))


def _shortest(a):
    s = repr(a)
    m, _, e = s.partition("e")
    e = int(e) if e else 0
    ip, _, fp = m.partition(".")
    digits = (ip + fp).lstrip("0")
    lead = len(ip) if ip != "0" else -(len(fp) - len(fp.lstrip("0")))
    digits = digits.rstrip("0") or "0"
    return digits, lead + e


# ── Operations (group A: row and column level) ───────────────────────────


def keep_columns(df, cols, p, roles, **_):
    keep = [c for c in df.columns if c in cols or roles.get(c, "feature") != "feature"]
    return df[keep], range(len(df))


def rename_column(df, cols, p, **_):
    return df.rename(columns={cols[0]: p["newName"]}), range(len(df))


def cast(df, cols, p, **_):
    df = df.copy()
    to = p.get("to", "Float")
    for c in cols:
        s = df[c]
        if to == "Float":
            df[c] = [None if v is None or (isinstance(v, float) and math.isnan(v)) else (float(v) if is_numeric(s) else _parse_float(v)) for v in s]
        elif to == "Integer":
            vals = []
            for v in s:
                f = None if v is None or (isinstance(v, float) and math.isnan(v)) else (float(v) if is_numeric(s) else _parse_float(v))
                vals.append(f if f is not None and float(f).is_integer() else None)
            df[c] = vals
        elif to in ("Text", "Categorical"):
            df[c] = [None if v is None or (isinstance(v, float) and math.isnan(v)) else (js_str(v) if is_numeric(s) else v) for v in s]
    return df, range(len(df))


def _parse_float(s):
    try:
        t = s.strip()
        return float(t) if re.fullmatch(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?", t) else None
    except Exception:
        return None


def sort_rows(df, cols, p, **_):
    desc = set(p.get("descending") or [])
    # Keys are taken in dataset column order (the selector resolves in table order), as in text_concat.
    cols = [c for c in df.columns if c in cols]
    d = df.copy()
    d["__pos"] = range(len(d))
    # pandas sorts text by Python string comparison = code-point order; missing last; stable.
    d = d.sort_values(by=cols, ascending=[c not in desc for c in cols], kind="stable", na_position=p.get("naPosition") or "last")
    return d.drop(columns="__pos"), d["__pos"].tolist()


def add_row_index(df, cols, p, **_):
    d = df.copy()
    d[p.get("name", "row_number")] = [float(p.get("start", 0) + i) for i in range(len(d))]
    return d, range(len(d))


def concat_columns(df, cols, p, others, **_):
    o = frame(others[p["other"]])
    suffix = p.get("suffix", "_right")
    o = o.rename(columns={c: (c + suffix if c in df.columns else c) for c in o.columns})
    return pd.concat([df.reset_index(drop=True), o.reset_index(drop=True)], axis=1), range(len(df))


def transpose(df, cols, p, **_):
    label = p.get("labelColumn")
    names = [js_str(v) if isinstance(v, float) else v for v in df[label]] if label else [f"row{i + 1}" for i in range(len(df))]
    t = df[cols].T
    t.columns = names
    t.insert(0, "variable", list(cols))
    return t.reset_index(drop=True), [-1] * len(cols)


def missing_indicator(df, cols, p, **_):
    # sklearn.impute.MissingIndicator(features="all"); each indicator right after its column.
    from sklearn.impute import MissingIndicator

    ind = MissingIndicator(features="all", missing_values=np.nan).fit_transform(df[cols].apply(lambda s: s.map(lambda v: np.nan if v is None else (v if not isinstance(v, str) else 0.0))).astype(float))
    out = {}
    for c in df.columns:
        out[c] = df[c]
        if c in cols:
            out[f"{c}_missing"] = ind[:, cols.index(c)].astype(float)
    return pd.DataFrame(out), range(len(df))


def _fill(df, cols, p, method):
    d = df.copy()
    lim = p.get("limit")
    g = p.get("groupBy")
    for c in cols:
        s = d[c]
        if g:
            d[c] = getattr(s.groupby(d[g], dropna=False), method)(limit=lim)
        else:
            d[c] = getattr(s, method)(limit=lim)
    return d, range(len(d))


def fill_forward(df, cols, p, **_):
    return _fill(df, cols, p, "ffill")


def fill_backward(df, cols, p, **_):
    return _fill(df, cols, p, "bfill")


def interpolate_linear(df, cols, p, **_):
    d = df.copy()
    order = p.get("orderBy")
    method = p.get("method") or "linear"
    for c in cols:
        s = d[c].astype(float)
        if method == "pad":
            d[c] = s.ffill(limit_area="inside").values
            continue
        if method == "nearest":
            if order:
                s.index = d[order].astype(float).values
            d[c] = s.interpolate(method="nearest", limit_area="inside").values
            continue
        if order:
            s.index = d[order].astype(float).values
            d[c] = s.interpolate(method="values", limit_area="inside").values
        else:
            d[c] = s.interpolate(method="linear", limit_area="inside").values
    return d, range(len(d))


def drop_rows_missing(df, cols, p, **_):
    how = p.get("how", "any")
    miss = df[cols].isna()
    if how == "any":
        keep = ~miss.any(axis=1)
    elif how == "all":
        keep = ~miss.all(axis=1)
    else:
        keep = miss.sum(axis=1) <= int(p.get("maxMissing", 1))
    rows = [i for i, k in enumerate(keep.tolist()) if k]
    return df.iloc[rows].reset_index(drop=True), rows


def power(df, cols, p, **_):
    d = df.copy()
    e, sh = float(p.get("exponent", 0.5)), float(p.get("shift", 0))
    with np.errstate(all="ignore"):
        for c in cols:
            y = np.power(d[c].astype(float).values + sh, e)
            d[c] = np.where(np.isfinite(y), y, np.nan)
    return d, range(len(d))


def binarize(df, cols, p, **_):
    # sklearn.preprocessing.Binarizer on the observed values; missing values stay missing.
    from sklearn.preprocessing import Binarizer

    d = df.copy()
    t = float(p.get("threshold", 0))
    for c in cols:
        v = d[c].astype(float).values
        ok = ~np.isnan(v)
        out = np.full(len(v), np.nan)
        if ok.any():
            out[ok] = Binarizer(threshold=t).fit_transform(v[ok].reshape(-1, 1))[:, 0]
        d[c] = out
    return d, range(len(d))


def round_(df, cols, p, **_):
    # Exact decimal rounding of the binary value, halves away from zero (decimal, ROUND_HALF_UP).
    import decimal

    decimal.getcontext().prec = 1200  # every double is exact at this precision (up to 1e308 and 5e-324)
    d = df.copy()
    k = int(p.get("decimals", 0))
    q = Decimal(1).scaleb(-k)
    for c in cols:
        d[c] = [np.nan if math.isnan(v) else float(Decimal(v).quantize(q, rounding=ROUND_HALF_UP)) for v in d[c].astype(float)]
    return d, range(len(d))


def _text(df, cols, fn, suffix=None):
    out = {}
    for c in df.columns:
        vals = [fn(v) if isinstance(v, str) else None for v in df[c]] if c in cols else None
        if suffix is None and c in cols:
            out[c] = vals
        else:
            out[c] = df[c]
            if c in cols:
                out[f"{c}_{suffix}"] = vals
    return pd.DataFrame(out), range(len(df))


def text_case(df, cols, p, **_):
    mode = p.get("mode", "trim")
    # JavaScript's String.prototype.trim / toLowerCase / toUpperCase (Unicode, locale-independent).
    ws = "\t\n\v\f\r \u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
    # The other modes are Python's own str methods (as pandas' .str accessor).
    fn = {"trim": lambda s: s.strip(ws), "lstrip": lambda s: s.lstrip(ws), "rstrip": lambda s: s.rstrip(ws), "lower": lambda s: s.lower(), "upper": lambda s: s.upper(), "title": lambda s: s.title(), "capitalize": lambda s: s.capitalize(), "swapcase": lambda s: s.swapcase()}[mode]
    return _text(df, cols, fn)


def text_length(df, cols, p, **_):
    return _text(df, cols, lambda s: float(len(s)), "length")


def text_extract(df, cols, p, **_):
    rx = re.compile(p.get("pattern", r"(\d+)"), re.ASCII)
    g = int(p.get("group", 1))

    def f(s):
        m = rx.search(s)
        return m.group(g) if m and m.group(g) is not None else None

    return _text(df, cols, f, "extract")


def text_replace(df, cols, p, **_):
    find, rep = p.get("find", ""), p.get("replaceWith", "")
    if p.get("regex"):
        rx = re.compile(find, re.ASCII)
        return _text(df, cols, lambda s: rx.sub(lambda _m: rep, s))
    return _text(df, cols, lambda s: s.replace(find, rep))


def text_split_part(df, cols, p, **_):
    delim, k = p.get("delimiter", ","), int(p.get("part", 1))

    def f(s):
        parts = s.split(delim)
        if k > 0:
            return parts[k - 1] if k <= len(parts) else None
        return parts[k] if -k <= len(parts) else None

    return _text(df, cols, f, "part")


def text_concat(df, cols, p, **_):
    sep, name, skip = p.get("separator", " "), p.get("name", "combined"), bool(p.get("skipMissing"))
    order = [c for c in df.columns if c in cols]  # SpinoML joins in dataset order (the column selector's order)
    vals = []
    for i in range(len(df)):
        parts = []
        missing = False
        for c in order:
            v = df[c].iloc[i]
            if v is None or (isinstance(v, float) and math.isnan(v)):
                missing = True
                continue
            parts.append(js_str(v) if not isinstance(v, str) else v)
        vals.append(None if missing and not skip else sep.join(parts))
    d = df.copy()
    d[name] = vals
    return d, range(len(d))


def recode(df, cols, p, **_):
    mapping = {}
    for m in p.get("mapping") or []:
        a, _, b = m.partition("=>")
        mapping[a] = b
    return _text(df, cols, lambda s: mapping.get(s, s))


# ---------------------------------------------------------------- fitted operations (group B)
# Every fitted operation learns on the training rows ("train", or all rows without a split) and
# applies to every row. Exact rational arithmetic (fractions) decides comparisons and scale factors.


def _train(df, train):
    return list(range(len(df))) if train is None else list(train)


def _num(v):
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def _fit_values(df, c, tr):
    return [df[c].iloc[i] for i in tr if _num(df[c].iloc[i])]


def scale_decimal(df, cols, p, train=None, **_):
    from fractions import Fraction as F

    tr = _train(df, train)
    d = df.copy()
    for c in cols:
        vals = _fit_values(df, c, tr)
        m = max((abs(F(v)) for v in vals), default=F(0))
        if m == 0:
            continue
        j = 0
        while m >= F(10) ** j:
            j += 1
        while m < F(10) ** (j - 1):
            j -= 1
        d[c] = [float(F(v) / F(10) ** j) if _num(v) else v for v in df[c]]
    return d, range(len(d))


def _dec_sqrt(fr):
    import decimal

    decimal.getcontext().prec = 80
    return decimal.Decimal(fr.numerator) / decimal.Decimal(fr.denominator)


def scale_pareto(df, cols, p, train=None, **_):
    # x' = (x − μ) / √σ, population σ (ddof 0, as StandardScaler); σ = 0 → divide by 1 (StandardScaler's rule).
    import decimal
    from fractions import Fraction as F

    tr = _train(df, train)
    d = df.copy()
    for c in cols:
        vals = [F(v) for v in _fit_values(df, c, tr)]
        if not vals:
            continue
        mu = sum(vals) / len(vals)
        var = sum((v - mu) ** 2 for v in vals) / len(vals)
        decimal.getcontext().prec = 80
        dv = decimal.Decimal(var.numerator) / decimal.Decimal(var.denominator)
        root = dv.sqrt().sqrt() if var > 0 else decimal.Decimal(1)
        # The fitted state is two doubles (μ and √σ), so the reference is the exact (x − μ_d) / r_d,
        # rounded once, with μ_d and r_d the correctly rounded state: an exact μ would ask more
        # than any double-state implementation can give (x − μ cancels on near-constant columns).
        mu_d = F(float(mu))
        r_d = F(float(root))
        d[c] = [float((F(v) - mu_d) / r_d) if _num(v) else v for v in df[c]]
    return d, range(len(d))


def frequency_encode(df, cols, p, train=None, **_):
    # pandas value_counts on training rows (missing excluded, also from the denominator); unseen → 0.
    from fractions import Fraction as F

    tr = _train(df, train)
    d = df.copy()
    for c in cols:
        seen = [_key(df[c].iloc[i]) for i in tr if _num(df[c].iloc[i])]
        counts = {}
        for k in seen:
            counts[k] = counts.get(k, 0) + 1
        total = len(seen)
        out = []
        for v in df[c]:
            if not _num(v):
                out.append(None)
                continue
            k = counts.get(_key(v), 0)
            out.append(float(k) if p.get("output") == "count" else (float(F(k, total)) if total else 0.0))
        d[c] = pd.Series(out, dtype="float64")
    return d, range(len(d))


def _key(v):
    return v if isinstance(v, str) else js_str(v)


def rare_group(df, cols, p, train=None, **_):
    tr = _train(df, train)
    d = df.copy()
    lab = p.get("label", "Other")
    for c in cols:
        counts = {}
        for i in tr:
            v = df[c].iloc[i]
            if _num(v):
                counts[_key(v)] = counts.get(_key(v), 0) + 1
        d[c] = [(_key(v) if counts.get(_key(v), 0) >= p["minCount"] else lab) if _num(v) else None for v in df[c]]
    return d, range(len(d))


def _quantile(sorted_vals, q):
    # numpy "linear" (type 7), exactly: h = (n − 1)·q.
    from fractions import Fraction as F

    n = len(sorted_vals)
    # The level is the decimal the user typed (shortest repr, as JavaScript prints it), not the binary
    # double: 0.05 means 5 %, so h = 20 × 0.05 lands exactly on an order statistic, as in numpy.
    h = (n - 1) * F(repr(float(q)))
    lo = math.floor(h)
    hi = min(lo + 1, n - 1)
    return sorted_vals[lo] + (h - lo) * (sorted_vals[hi] - sorted_vals[lo])


def _median(sv):
    from fractions import Fraction as F

    n = len(sv)
    return sv[n // 2] if n % 2 else (sv[n // 2 - 1] + sv[n // 2]) / F(2)


def _outlier_rule(vals, p):
    """Exact (fractions) outlier test learned from vals; missing values are never outliers."""
    from fractions import Fraction as F

    sv = sorted(F(v) for v in vals)
    if not sv:
        return lambda x: False
    m = p["method"]
    if m == "z":
        mu = sum(sv) / len(sv)
        # Sample standard deviation (ddof 1), as the engine documents; one value: no spread, no outlier.
        var = sum((v - mu) ** 2 for v in sv) / (len(sv) - 1) if len(sv) > 1 else F(0)
        t = F(p["zThreshold"])
        return lambda x: var > 0 and (F(x) - mu) ** 2 > t * t * var  # |x − mean| / s > t
    if m == "mod_z":
        med = _median(sv)
        mad = _median(sorted(abs(v - med) for v in sv))
        c, t = F(0.6745), F(p["modZThreshold"])
        return lambda x: mad > 0 and c * abs(F(x) - med) > t * mad
    if m == "iqr":
        q1, q3 = _quantile(sv, 0.25), _quantile(sv, 0.75)
        k = F(p["iqrMultiplier"]) * (q3 - q1)
        lo, hi = q1 - k, q3 + k
    else:
        lo, hi = _quantile(sv, p["percentileLow"]), _quantile(sv, p["percentileHigh"])
    return lambda x: F(x) < lo or F(x) > hi


def outliers_remove_rows(df, cols, p, train=None, **_):
    tr = _train(df, train)
    rule = {c: _outlier_rule(_fit_values(df, c, tr), p) for c in cols}
    trs = set(tr)
    keep = [i for i in range(len(df)) if not (i in trs and any(_num(df[c].iloc[i]) and rule[c](df[c].iloc[i]) for c in cols))]
    return df.iloc[keep].reset_index(drop=True), keep


def outliers_multivariate_remove(df, cols, p, train=None, **_):
    # LOF: sklearn LocalOutlierFactor on the training rows (negative_outlier_factor_, k neighbours),
    # flagged when the factor > 1.5 (or by sklearn's contamination offset);
    # Mahalanobis: EmpiricalCovariance on the training rows, squared distance > χ²_p(q).
    from scipy.stats import chi2
    from sklearn.covariance import EmpiricalCovariance
    from sklearn.neighbors import LocalOutlierFactor

    tr = _train(df, train)
    X = df[cols].to_numpy(dtype=float)
    Xt = X[tr]
    flag = set()
    if p["method"] == "lof":
        cont = p.get("contamination")
        m = LocalOutlierFactor(n_neighbors=p["nNeighbors"], contamination=cont if cont is not None else "auto").fit(Xt)
        lof = -m.negative_outlier_factor_
        if cont is None:
            out = lof > 1.5
        else:
            out = m.negative_outlier_factor_ < m.offset_
        flag = {tr[k] for k in range(len(tr)) if out[k]}
    elif p["method"] == "mahalanobis":
        m = EmpiricalCovariance().fit(Xt)
        dist = m.mahalanobis(Xt)
        thr = chi2.ppf(p["chi2Quantile"], len(cols))
        flag = {tr[k] for k in range(len(tr)) if dist[k] > thr}
    else:
        raise ValueError("isolation forest: no deterministic reference (random trees)")
    keep = [i for i in range(len(df)) if i not in flag]
    return df.iloc[keep].reset_index(drop=True), keep


def correlation_filter(df, cols, p, roles=None, train=None, **_):
    tr = _train(df, train)
    sub = df.iloc[tr]
    feats = [c for c in df.columns if c in cols and (roles or {}).get(c, "feature") == "feature"]
    target = next((c for c in df.columns if (roles or {}).get(c) == "target"), None)
    r = sub[feats].astype(float).corr(method="pearson")
    ry = {c: abs(sub[c].astype(float).corr(sub[target].astype(float))) for c in feats} if target is not None else None
    pairs = []
    for a in range(len(feats)):
        for b in range(a + 1, len(feats)):
            v = abs(r.iloc[a, b])
            if v > p["threshold"]:
                pairs.append((v, a, b))
    pairs.sort(key=lambda t: (-t[0], t[1], t[2]))
    dropped = set()
    for _, a, b in pairs:
        ca, cb = feats[a], feats[b]
        if ca in dropped or cb in dropped:
            continue
        if ry is not None:
            dropped.add(ca if ry[ca] < ry[cb] else cb)
        else:
            dropped.add(cb)
    d = df[[c for c in df.columns if c not in dropped]]
    return d, range(len(d))


def _estimator(p, classify):
    from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression

    a = p.get("algorithm")
    params = json.loads(p.get("algorithmParams") or "{}")
    if a == "linear_regression":
        return LinearRegression()
    if a == "lasso":
        return Lasso(alpha=params.get("alpha", 1.0), max_iter=100000, tol=1e-12)
    if a == "ridge":
        from sklearn.linear_model import Ridge

        return Ridge(alpha=params.get("alpha", 1.0))
    if a == "elastic_net":
        from sklearn.linear_model import ElasticNet

        return ElasticNet(alpha=params.get("alpha", 1.0), l1_ratio=params.get("l1Ratio", 0.5), max_iter=100000, tol=1e-12)
    if a == "logistic_regression":
        return LogisticRegression(C=params.get("C", 1.0), max_iter=100000, tol=1e-12)
    raise ValueError(f"no deterministic reference for {a}")


def _xy(df, cols, roles, train):
    tr = _train(df, train)
    feats = [c for c in df.columns if c in cols and (roles or {}).get(c, "feature") == "feature"]
    target = next(c for c in df.columns if (roles or {}).get(c) == "target")
    X = df.iloc[tr][feats].to_numpy(dtype=float)
    y = df.iloc[tr][target]
    # A numeric target is a regression target in SpinoML; a text target is a classification target.
    classify = (roles or {}).get("__task") == "classification" or not pd.api.types.is_numeric_dtype(df[target])
    return feats, X, (y.astype(str).to_numpy() if classify else y.to_numpy(dtype=float)), classify


def select_from_model(df, cols, p, roles=None, train=None, **_):
    from sklearn.feature_selection import SelectFromModel

    feats, X, y, classify = _xy(df, cols, roles, train)
    th = p.get("threshold", "auto")
    th = None if th == "auto" else (float(th) if th.replace(".", "", 1).replace("e-", "", 1).isdigit() else th)
    mf = p.get("maxFeatures") or None
    sel = SelectFromModel(_estimator(p, classify), threshold=th, max_features=mf).fit(X, y)
    kept = {f for f, k in zip(feats, sel.get_support()) if k}
    d = df[[c for c in df.columns if c not in feats or c in kept]]
    return d, range(len(d))


def sequential_select(df, cols, p, roles=None, train=None, **_):
    from sklearn.feature_selection import SequentialFeatureSelector
    from sklearn.model_selection import KFold, StratifiedKFold

    feats, X, y, classify = _xy(df, cols, roles, train)
    nf = p.get("nFeatures", 0.5)
    n = "auto" if nf == 0 else (int(nf) if nf >= 1 else nf)
    cv = (StratifiedKFold if classify else KFold)(n_splits=p.get("cvFolds", 5))
    scoring = None if p.get("scoring", "auto") == "auto" else p["scoring"]
    sel = SequentialFeatureSelector(_estimator(p, classify), n_features_to_select=n, tol=p.get("tol", 0) if n == "auto" else None, direction=p.get("direction", "forward"), cv=cv, scoring=scoring).fit(X, y)
    kept = {f for f, k in zip(feats, sel.get_support()) if k}
    d = df[[c for c in df.columns if c not in feats or c in kept]]
    return d, range(len(d))


OPS = {f.__name__.rstrip("_"): f for f in [keep_columns, rename_column, cast, sort_rows, add_row_index, concat_columns, transpose, missing_indicator, fill_forward, fill_backward, interpolate_linear, drop_rows_missing, power, binarize, round_, text_case, text_length, text_extract, text_replace, text_split_part, text_concat, recode, scale_decimal, scale_pareto, frequency_encode, rare_group, outliers_remove_rows, outliers_multivariate_remove, correlation_filter, select_from_model, sequential_select]}


def main():
    results = []
    for c in json.load(sys.stdin)["cases"]:
        try:
            df = corpus_frame(c["corpus"], c.get("load")) if c.get("corpus") else frame(c["data"])
            out, rows = OPS[c["op"]](df, c["columns"], c["params"], roles=c.get("roles") or {}, others=c.get("others") or {}, train=c.get("train"), types=c.get("types") or {}, ref=c.get("ref"))
            results.append(table(out, list(rows)))
        except Exception as e:  # reported, never hidden
            results.append({"error": f"{type(e).__name__}: {e}"})
    emit({"results": results})


if __name__ == "__main__":
    main()
