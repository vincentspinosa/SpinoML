#!/usr/bin/env python3
"""
References for SpinoML's preprocessing operations, one function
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
    # Keys are taken in the order they are given, as pandas does.
    d = df.copy()
    d["__pos"] = range(len(d))
    # pandas sorts text by Python string comparison = code-point order; missing last; stable.
    d = d.sort_values(by=cols, ascending=[c not in desc for c in cols], kind="stable", na_position=p.get("naPosition") or "last")
    return d.drop(columns="__pos"), d["__pos"].tolist()


def add_row_index(df, cols, p, **_):
    d = df.copy()
    d[p.get("name", "row_number")] = [float(p.get("start", 0) + i) for i in range(len(d))]
    return d, range(len(d))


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


def text_concat(df, cols, p, **_):
    sep, name, skip = p.get("separator", " "), p.get("name", "combined"), bool(p.get("skipMissing"))
    order = list(cols)  # in the order they are given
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


OPS = {f.__name__.rstrip("_"): f for f in [keep_columns, rename_column, cast, sort_rows, add_row_index, missing_indicator, fill_forward, interpolate_linear, drop_rows_missing, text_case, text_length, text_extract, text_replace, text_concat, recode, rare_group, outliers_remove_rows, correlation_filter]}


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
