#!/usr/bin/env python3
"""References for the operations added to close the pandas gaps (Plan MVP Improvement M5.1); same
protocol as ops.py. Each function calls the pandas method the operation documents, on the same
cells; conventions (new column names and places) are SpinoML's, as documented.

stdin:  {"cases": [{"op", "corpus" | "data", "types", "columns", "params", "roles", "others", "train", "ref"}]}
stdout: {"results": [{"names", "rows", "cols"} | {"error"}]}
"""
import calendar
import datetime as dt
import json
import os
import sys
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import emit  # noqa: E402
from ops import _train, corpus_frame, frame, table  # noqa: E402
from ops2 import _instant, insert_after  # noqa: E402


def _numeric_col(df, c, types):
    return types.get(c) not in ("Text", "Date", "Datetime") and pd.api.types.is_numeric_dtype(df[c])


def _uniq(base, taken):
    if base not in taken:
        return base
    k = 2
    while f"{base}_{k}" in taken:
        k += 1
    return f"{base}_{k}"


# ── values and rows ──────────────────────────────────────────────────────────


def replace_values(df, cols, p, types=None, **_):
    types = types or {}
    d = df.copy()
    new = p.get("replaceWith")
    new = None if new in (None, "") else new
    for c in cols:
        t = types.get(c)
        if t == "Boolean":
            vals = [x for x in (v.strip().lower() for v in p["values"]) if x in ("true", "1", "false", "0")]
            look = [1.0 if v in ("true", "1") else 0.0 for v in vals]
            rep = np.nan if new is None else (1.0 if new.strip().lower() in ("true", "1") else 0.0)
            d[c] = d[c].replace(look, rep)
        elif _numeric_col(df, c, types):
            look = [float(v) for v in p["values"] if v.strip() != ""]
            d[c] = d[c].astype(float).replace(look, np.nan if new is None else float(new))
        else:
            d[c] = d[c].replace(list(p["values"]), None if new is None else new)
    return d, range(len(d))


def keep_rows_position(df, cols, p, **_):
    pos = pd.Series(range(len(df)))
    if p.get("mode") == "last":
        sel = pos.tail(p["n"])
    elif p.get("mode") == "range":
        sel = pos.iloc[p["start"] - 1 : p.get("end")]
    else:
        sel = pos.head(p["n"])
    rows = sel.tolist()
    return df.iloc[rows], rows


def top_n_rows(df, cols, p, **_):
    d = df.copy()
    d.index = range(len(d))
    c = cols[0]
    s = d[[c]].astype(float)
    if p["n"] >= len(d):
        # pandas then returns sort_values(...).head(n) with its default (unstable) quicksort; SpinoML
        # documents ties in row order, i.e. the same call with kind="stable".
        rows = s.sort_values(c, ascending=p.get("order") == "smallest", kind="stable", na_position="last").index.tolist()
        return df.iloc[rows], rows
    r = (s.nsmallest if p.get("order") == "smallest" else s.nlargest)(p["n"], c, keep=p.get("keep", "first"))
    rows = r.index.tolist()
    return df.iloc[rows], rows


def reorder_columns(df, cols, p, **_):
    listed = list(p["order"])
    rest = [c for c in df.columns if c not in listed]
    return df[rest + listed] if p.get("position") == "last" else df[listed + rest], range(len(df))


def flag_duplicates(df, cols, p, **_):
    d = df.copy()
    keep = p.get("keep", "first")
    name = _uniq(p.get("name", "is_duplicate"), set(df.columns))
    d[name] = df.duplicated(subset=[c for c in df.columns if c in cols], keep=False if keep == "none" else keep).astype(float)
    return d, range(len(d))


def explode_rows(df, cols, p, **_):
    c = cols[0]
    d = df.copy()
    d["__pos"] = range(len(d))
    d[c] = d[c].str.split(p["separator"])
    d = d.explode(c)
    return d.drop(columns="__pos"), d["__pos"].tolist()


# ── text ─────────────────────────────────────────────────────────────────────


def _inplace(df, cols, fn):
    d = df.copy()
    for c in cols:
        d[c] = d[c].map(lambda v: fn(v) if isinstance(v, str) else None)
    return d, range(len(d))


def text_pad(df, cols, p, **_):
    w, side, fill = p.get("width", 8), p.get("side", "left"), p.get("fillChar", " ")
    d = df.copy()
    for c in cols:
        s = d[c].astype(object).where(d[c].notna(), None)
        d[c] = s.str.zfill(w) if side == "zeros" else s.str.pad(w, side=side, fillchar=fill)
    return d, range(len(d))


def text_slice(df, cols, p, **_):
    d = df.copy()
    for c in cols:
        d[c] = d[c].astype(object).where(d[c].notna(), None).str.slice(p.get("start"), p.get("stop"), p.get("step", 1))
    return d, range(len(d))


def text_normalize(df, cols, p, **_):
    mode = p.get("mode", "remove_accents")
    if mode == "remove_accents":
        return _inplace(df, cols, lambda s: unicodedata.normalize("NFC", "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn")))
    d = df.copy()
    for c in cols:
        d[c] = d[c].astype(object).where(d[c].notna(), None).str.normalize(mode)
    return d, range(len(d))


def text_count(df, cols, p, **_):
    import re

    pat = p["pattern"] if p.get("regex") else re.escape(p["pattern"])
    d = df.copy()
    for c in cols:
        name = _uniq(f"{c}_count", set(d.columns))
        d = insert_after(d, c, {name: d[c].astype(object).where(d[c].notna(), None).str.count(pat).astype(float)})
    return d, range(len(d))


def text_split_columns(df, cols, p, **_):
    k = p.get("parts", 2)
    d = df.copy()
    for c in cols:
        parts = d[c].astype(object).where(d[c].notna(), None).str.split(p["separator"], n=k - 1, expand=True).reindex(columns=range(k))
        new = {}
        for j in range(k):
            name = _uniq(f"{c}_{j + 1}", set(d.columns) | set(new))
            new[name] = parts[j].astype(object).where(parts[j].notna(), None)
        d = insert_after(d, c, new)
    return d, range(len(d))


def multi_label_one_hot(df, cols, p, train=None, **_):
    tr = _train(df, train)
    sep = p.get("separator", "|")
    d = df.copy()
    for c in cols:
        s = df[c].astype(object).where(df[c].notna(), None)
        labels = sorted(set(s.iloc[tr].str.get_dummies(sep).columns))
        dummies = s.str.get_dummies(sep).reindex(columns=labels, fill_value=0)
        taken = set(d.columns) - ({c} if p.get("dropOriginal", True) else set())
        new = {}
        for lab in labels:
            name = _uniq(f"{c}_{lab}", taken | set(new))
            new[name] = dummies[lab].astype(float).values
        d = insert_after(d, c, new)
        if p.get("dropOriginal", True):
            d = d.drop(columns=c)
    return d, range(len(d))


# ── dates ────────────────────────────────────────────────────────────────────


def _offset(s):
    """(local datetime, utc offset) of an ISO cell; dates are naive midnights."""
    if s is None:
        return None
    t = dt.datetime.fromisoformat(s.replace("Z", "+00:00")) if "T" in s else dt.datetime.fromisoformat(s + "T00:00:00")
    return t.replace(tzinfo=None), (t.utcoffset() if t.tzinfo else dt.timedelta(0))


def _cell_out(local, off, kind):
    if kind == "Date":
        return local.strftime("%Y-%m-%d")
    epoch = dt.datetime(1970, 1, 1)
    return float((local - off - epoch) // dt.timedelta(milliseconds=1))


def _date_derive(df, cols, p, types, suffix, fn, out_kind=None):
    d = df.copy()
    for c in cols:
        kind = types.get(c, "Date")
        vals = []
        for v in df[c]:
            lo = _offset(v if isinstance(v, str) else None)
            vals.append(None if lo is None else fn(lo[0], lo[1], kind))
        name = _uniq(f"{c}_{suffix}", set(d.columns))
        d = insert_after(d, c, {name: pd.Series(vals, dtype=object if (out_kind or kind) != "Datetime" else "float64")})
    return d, range(len(d))


def date_truncate(df, cols, p, types=None, **_):
    unit = p.get("unit", "month")
    freq = {"year": "Y", "quarter": "Q", "month": "M", "week": "W"}

    def fn(local, off, kind):
        ts = pd.Timestamp(local)
        t = ts.floor({"day": "D", "hour": "h", "minute": "min"}[unit]) if unit in ("day", "hour", "minute") else ts.to_period(freq[unit]).start_time
        return _cell_out(t.to_pydatetime(), off, kind)

    return _date_derive(df, cols, p, types or {}, unit, fn)


def date_shift(df, cols, p, types=None, **_):
    n, unit = p.get("amount", 1), p.get("unit", "days")

    def fn(local, off, kind):
        t = pd.Timestamp(local) + pd.DateOffset(**{unit: n})
        return _cell_out(t.to_pydatetime(), off, kind)

    return _date_derive(df, cols, p, types or {}, f"plus{n}{unit}", fn)


def date_to_text(df, cols, p, types=None, **_):
    fmt = p.get("format", "%Y-%m-%d")
    return _date_derive(df, cols, p, types or {}, "text", lambda local, off, kind: pd.Timestamp(local).strftime(fmt), out_kind="Text")


# ── combining ────────────────────────────────────────────────────────────────


def _key_values(df, c, types):
    t = types.get(c)
    if t in ("Date", "Datetime"):
        return [float(_instant(v)[0]) if isinstance(v, str) else np.nan for v in df[c]]
    return df[c].astype(float).tolist()


def join_asof(df, cols, p, others=None, types=None, **_):
    o = frame(others[p["other"]])
    lk, rk = p["leftKey"], p["rightKey"]
    temporal = (types or {}).get(lk) in ("Date", "Datetime")
    left = df.copy()
    left["__pos"] = range(len(left))
    left["__k"] = _key_values(df, lk, types or {})
    right = o.copy()
    right["__j"] = range(len(right))
    right["__k"] = o[rk].astype(float).tolist()
    lb, rb = list(p.get("leftBy") or []), list(p.get("rightBy") or [])
    tol = p.get("tolerance")
    if tol is not None and temporal:
        tol = tol * 86400000
    ls = left.sort_values("__k", kind="stable")
    rs = right.sort_values("__k", kind="stable")
    m = pd.merge_asof(ls, rs[["__k", "__j"] + rb], on="__k", left_by=lb or None, right_by=rb or None, direction=p.get("direction", "backward"), tolerance=tol, allow_exact_matches=p.get("allowExactMatches", True))
    match = dict(zip(m["__pos"], m["__j"]))
    out = df.copy()
    taken = set(out.columns)
    suffix = p.get("suffix", "_right")
    for c in o.columns:
        if c in [rk] + rb or c.startswith("__"):
            continue
        name = c + suffix if c in taken else c
        name = _uniq(name, taken)
        taken.add(name)
        vals = []
        for i in range(len(df)):
            j = match.get(i)
            vals.append(None if j is None or pd.isna(j) else o[c].iloc[int(j)])
        out[name] = pd.Series([None if (isinstance(v, float) and np.isnan(v)) else v for v in vals], dtype=object if any(isinstance(v, str) for v in vals) else "float64")
    return out, range(len(out))


def fill_from_other(df, cols, p, others=None, **_):
    """combine_first on the keys, for the rows of df: a missing cell takes the other dataset's value
    on the row with the same keys (keys unique there; a missing key never matches)."""
    o = frame(others[p["other"]])
    lk, rk = list(p["leftKeys"]), list(p["rightKeys"])
    if o.set_index(rk).index.duplicated().any():
        raise ValueError("keys repeat in the other dataset")
    key = lambda frame_, ks, i: None if any(pd.isna(frame_[k].iloc[i]) for k in ks) else tuple(frame_[k].iloc[i] for k in ks)  # noqa: E731
    index = {key(o, rk, j): j for j in range(len(o)) if key(o, rk, j) is not None}
    d = df.copy()
    for c in cols:
        lookup = pd.Series([o[c].iloc[index[key(df, lk, i)]] if key(df, lk, i) in index else None for i in range(len(df))], index=df.index, dtype=object)
        d[c] = df[c].astype(object).where(df[c].notna(), lookup)
    return d, range(len(d))


def row_number_in_group(df, cols, p, **_):
    d = df.copy()
    name = _uniq(p.get("name", "row_in_group"), set(df.columns))
    g = p.get("groupBy")
    pos = df.groupby(g, dropna=False, sort=False).cumcount() if g else pd.Series(range(len(df)))
    d[name] = (pos + p.get("start", 0)).astype(float).values
    return d, range(len(d))


def ewm_mean(df, cols, p, **_):
    form, value = p.get("form", "span"), p.get("value", 3)
    kw = {form: value, "adjust": p.get("adjust", True), "ignore_na": p.get("ignoreNa", False), "min_periods": p.get("minPeriods", 0)}
    g = p.get("groupBy")
    d = df.copy()
    for c in cols:
        s = df[c].astype(float)
        r = s.groupby(df[g], dropna=False, sort=False).transform(lambda x: x.ewm(**kw).mean()) if g else s.ewm(**kw).mean()
        name = _uniq(f"{c}_ewm_{form}{value}", set(d.columns))
        d = insert_after(d, c, {name: r.values})
    return d, range(len(d))


OPS = {f.__name__: f for f in [replace_values, keep_rows_position, top_n_rows, reorder_columns, flag_duplicates, explode_rows, text_pad, text_slice, text_normalize, text_count, text_split_columns, multi_label_one_hot, date_truncate, date_shift, date_to_text, join_asof, fill_from_other, row_number_in_group, ewm_mean]}


def main():
    results = []
    for c in json.load(sys.stdin)["cases"]:
        try:
            df = corpus_frame(c["corpus"], c.get("load")) if c.get("corpus") else frame(c["data"])
            out, rows = OPS[c["op"]](df, c["columns"], c["params"], roles=c.get("roles") or {}, others=c.get("others") or {}, train=c.get("train"), types=c.get("types") or {}, ref=c.get("ref"))
            for name, t in (c.get("types") or {}).items():
                if t == "Datetime" and name in out.columns:  # SpinoML represents a datetime by its instant (epoch ms)
                    out[name] = [None if not isinstance(v, str) else float(_instant(v)[0]) for v in out[name]]
            results.append(table(out, list(rows)))
        except Exception as e:  # reported, never hidden
            results.append({"error": f"{type(e).__name__}: {e}"})
    emit({"results": results})


if __name__ == "__main__":
    main()
