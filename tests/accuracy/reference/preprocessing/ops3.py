#!/usr/bin/env python3
"""References for the operations computed with one pandas method; same protocol as ops.py. Each function
calls the pandas method the operation documents, on the same cells; conventions (new column names and places)
are SpinoML's, as documented.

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


def _uniq(base, taken):
    if base not in taken:
        return base
    k = 2
    while f"{base}_{k}" in taken:
        k += 1
    return f"{base}_{k}"


# ── values and rows ──────────────────────────────────────────────────────────


# ── text ─────────────────────────────────────────────────────────────────────


def text_count(df, cols, p, **_):
    import re

    pat = p["pattern"] if p.get("regex") else re.escape(p["pattern"])
    d = df.copy()
    for c in cols:
        name = _uniq(f"{c}_count", set(d.columns))
        d = insert_after(d, c, {name: d[c].astype(object).where(d[c].notna(), None).str.count(pat).astype(float)})
    return d, range(len(d))


# ── dates ────────────────────────────────────────────────────────────────────


# ── combining ────────────────────────────────────────────────────────────────


OPS = {f.__name__: f for f in [text_count]}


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
