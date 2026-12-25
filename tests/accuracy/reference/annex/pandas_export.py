"""Generated pandas / scikit-learn code (Proving scientific accuracy §3.1): the script SpinoML exports for a
preprocessing run is executed as is on the original CSV — only the training-row selection is pinned to
SpinoML's partition (numpy's shuffle differs from SpinoML's PRNG; partitions are verified by splits.*) — and
the numeric columns it produces are returned in SpinoML's order (missing as null)."""
import json, math, os, re, sys, tempfile
import numpy as np


def run(c):
    code = re.sub(r"is_train = df\.index\.isin\(_tr\)", f"is_train = df.index.isin({json.dumps(c['train'])})", c["code"])
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "data.csv"), "w", encoding="utf-8") as f:
            f.write(c["csv"])
        cwd = os.getcwd()
        os.chdir(d)
        try:
            g = {}
            exec(compile(code, "generated.py", "exec"), g)
        finally:
            os.chdir(cwd)
    df = g["df"]
    out = []
    for name in c["columns"]:
        if name not in df.columns:
            return [None] * len(c["columns"])
        for v in df[name].astype(float).tolist():
            out.append(None if v is None or (isinstance(v, float) and math.isnan(v)) else ("inf" if v == math.inf else "-inf" if v == -math.inf else v))
    return out


d = json.load(sys.stdin)
print(json.dumps({"results": [run(c) for c in d["cases"]]}))
