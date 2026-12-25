#!/usr/bin/env python3
"""
Reference for SpinoML's "Min-max scale" (scale_minmax): sklearn.preprocessing.MinMaxScaler fitted on
the training rows only, applied to every row (NaN ignored in fit and kept in transform).

stdin:  {"cases": [{"corpus": name | null, "data": {col: [values]} | null, "columns": [...],
                    "train": [row positions], "low": float, "high": float, "clip": bool}, ...]}
stdout: {"results": [{col: [values]}, ...], "exact": [{col: [values]}, ...], "versions": {...}}
A case names a corpus file (read here, hash-checked) or carries its data (fuzzing inputs).

"exact" is the same definition computed in exact rational arithmetic (fractions.Fraction), then
rounded once to float64: low + (x - min) * (high - low) / (max - min), with min and max over the
training rows (NaN ignored), a zero range replaced by 1 (scikit-learn's definition), and clipping.
It decides which side is right when scikit-learn's own rounding error exceeds the tolerance
(Proving scientific accuracy §3.1.3).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import sklearn
from sklearn.preprocessing import MinMaxScaler

from common import column, emit
from fractions import Fraction
import math


def exact(X, tr, low, high, clip):
    out = []
    for j in range(X.shape[1]):
        col = [Fraction(float(v)) for v in X[tr, j] if not math.isnan(v)]
        lo, hi = min(col), max(col)
        rng = (hi - lo) or Fraction(1)
        scale = (Fraction(high) - Fraction(low)) / rng
        vals = []
        for v in X[:, j]:
            if math.isnan(v):
                vals.append(math.nan)
                continue
            y = Fraction(low) + (Fraction(float(v)) - lo) * scale
            if clip:
                y = min(max(y, Fraction(low)), Fraction(high))
            vals.append(float(y))
        out.append(vals)
    return out


def main():
    payload = json.load(sys.stdin)
    results = []
    exacts = []
    for c in payload["cases"]:
        if c.get("corpus"):
            X = np.column_stack([column(c["corpus"], k) for k in c["columns"]])
        else:
            X = np.column_stack([[np.nan if v is None else v for v in c["data"][k]] for k in c["columns"]])
        tr = np.array(c["train"], dtype=int)
        s = MinMaxScaler(feature_range=(c["low"], c["high"]), clip=c["clip"]).fit(X[tr])
        out = s.transform(X)
        results.append({k: out[:, j].tolist() for j, k in enumerate(c["columns"])})
        ex = exact(X, tr, c["low"], c["high"], c["clip"])
        exacts.append({k: ex[j] for j, k in enumerate(c["columns"])})
    emit({"results": results, "exact": exacts, "versions": {"numpy": np.__version__, "scikit-learn": sklearn.__version__}})


if __name__ == "__main__":
    main()
