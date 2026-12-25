"""CSV import against pandas.read_csv (Proving scientific accuracy §3.1).
Each case sends the file bytes (base64), the pandas arguments mirroring SpinoML's settings, and SpinoML's parsed
columns (name, stored type, values with null for missing). pandas reads the bytes independently
(keep_default_na=False with SpinoML's missing tokens, float_precision="round_trip", nullable dtypes, values
stripped); a column is a date column when every non-missing value parses with the given format. Output per
column: [stored type matches (1/0), every value matches (1/0)] — SpinoML's side is all ones.
Types: Integer ↔ Int64, Float ↔ Float64, Boolean ↔ boolean, Categorical / Text ↔ string, Date ↔ dates.
round_trip: pandas reads SpinoML's exported CSV and must find SpinoML's imported columns; and SpinoML's
re-import of its export must equal its import (checked on its side, sent as selfEqual)."""
import base64, io, json, math, sys
import numpy as np
import pandas as pd

TOKENS = ["", "NA", "N/A", "NaN", "nan", "null", "-", "?"]
BOOL_T = {"true", "1", "yes", "t", "y"}
BOOL_F = {"false", "0", "no", "f", "n"}


def read(raw, a):
    """pandas.read_csv on the bytes: cells read as text, stripped, missing tokens masked and affixes removed
    (SpinoML's settings, applied by hand), then the cleaned table parsed again by read_csv for its own type
    inference (int64 → Int64, float64 → Float64, bool → boolean, object → string)."""
    a = dict(a)
    enc = a.pop("encoding", "utf-8")
    dates = a.pop("dates", None)
    affix = a.pop("affix", {})
    colna = a.pop("columnNa", {})
    tokens = a.pop("tokens", TOKENS)
    sep = a.get("sep", ",")
    raw_df = pd.read_csv(io.StringIO(raw.decode(enc)), sep=sep, dtype=str, keep_default_na=False, na_filter=False)
    # SpinoML convention (divergence, src/validation/divergences.ts): a line whose fields are all empty is a
    # blank line and is skipped (pandas keeps it as a row of missing values).
    raw_df = raw_df[~(raw_df.apply(lambda col: col.str.strip() == "")).all(axis=1)].reset_index(drop=True)
    empty = {c: raw_df[c].str.strip() == "" for c in raw_df.columns}
    clean = {}
    for c in raw_df.columns:
        v = raw_df[c].str.strip()
        miss = v.isin(tokens + colna.get(c, []))
        if c in affix:
            pre, suf = affix[c]
            v = v.str.removeprefix(pre).str.removesuffix(suf).str.strip()
        clean[c] = v.mask(miss, "")
    text = pd.DataFrame(clean).to_csv(index=False, sep=sep)
    df = pd.read_csv(io.StringIO(text), keep_default_na=False, na_values=[""], float_precision="round_trip", dtype_backend="numpy_nullable", **a)
    for c in df.columns:
        t = str(df[c].dtype)
        df[c] = df[c].astype({"int64": "Int64", "float64": "Float64", "bool": "boolean"}.get(t, "string" if t == "object" else t))
        # SpinoML conventions (divergences): a column without any value is Text; a column whose values are all
        # boolean tokens (true/false, yes/no, t/f, y/n, 1/0, any case) is Boolean; in a Text column an empty
        # field is empty text, not missing (P-01).
        nonmiss = raw_df[c].str.strip()[~raw_df[c].str.strip().isin(tokens + colna.get(c, []))]
        if df[c].isna().all():
            df[c] = pd.Series([""] * len(df), dtype="string").mask(~empty[c])
            continue
        low = nonmiss.str.lower()
        if c not in affix and len(low) and low.isin(BOOL_T | BOOL_F).all():
            df[c] = pd.array([None if m else (v in BOOL_T) for m, v in zip(raw_df[c].str.strip().isin(tokens + colna.get(c, [])), raw_df[c].str.strip().str.lower())], dtype="boolean")
        elif str(df[c].dtype) == "string":
            df[c] = df[c].mask(empty[c] & df[c].isna(), "")
        if dates and df[c].dtype == "string" and df[c].notna().any():
            parsed = pd.to_datetime(df[c], format=dates, errors="coerce")
            if parsed.notna().sum() == df[c].notna().sum():
                df[c] = parsed.dt.strftime("%Y-%m-%d").astype("string")
                df.attrs.setdefault("dates", []).append(c)
    return df


def kind(df, c):
    t = df[c].dtype
    if c in df.attrs.get("dates", []):
        return "Date"
    if str(t) == "Int64":
        return "Integer"
    if str(t) == "Float64":
        return "Float"
    if str(t) == "boolean":
        return "Boolean"
    return "String"


def same(a, b, k):
    try:
        return _same(a, b, k)
    except (TypeError, ValueError):
        return False


def _same(a, b, k):
    if a is None or b is None or (isinstance(b, float) and math.isnan(b)):
        return a is None and (b is None or b is pd.NA or (isinstance(b, float) and math.isnan(b)))
    if k == "Float":
        a = {"inf": math.inf, "-inf": -math.inf}.get(a, a)
        return float(a) == float(b)
    if k == "Integer":
        return int(a) == int(b)
    if k == "Boolean":
        return bool(a) == bool(b)
    return str(a).strip() == str(b).strip()


def compare(df, cols):
    out = []
    if list(df.columns) != [c["name"] for c in cols]:
        return [0] * (2 * len(cols))
    for c in cols:
        k = kind(df, c["name"])
        sp = {"Integer": "Integer", "Float": "Float", "Boolean": "Boolean", "Date": "Date", "Categorical": "String", "Text": "String"}.get(c["type"], c["type"])
        vals = [None if v is pd.NA else v for v in df[c["name"]].tolist()]
        if c["type"] == "Categorical":  # P-01 (empty field = empty text) applies to Text columns only
            vals = [None if v == "" else v for v in vals]
        ok = len(vals) == len(c["values"]) and all(same(a, b, sp) for a, b in zip(c["values"], vals))
        out += [1 if sp == k else 0, 1 if ok else 0]
    return out


def one(item, c):
    raw = base64.b64decode(c["bytes"])
    if item == "round_trip":
        # pandas reads SpinoML's export: the same columns, types and values as SpinoML's import.
        return compare(read(c["exported"].encode("utf-8"), c["exportPandas"]), c["columns"]) + [c["selfEqual"]]
    return compare(read(raw, c["pandas"]), c["columns"])


d = json.load(sys.stdin)
print(json.dumps({"results": [one(d["item"], c) for c in d["cases"]]}))
