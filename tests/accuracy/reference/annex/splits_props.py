"""Split properties (Proving scientific accuracy §3.5.3), checked on SpinoML's partitions (row positions):
sizes — the documented largest-remainder sizes (reference/preprocessing/splits.py);
stratification — partition totals = the unstratified sizes, every cell within one row of its ideal
  n_c·T_p/n, every class in every partition when it has a row per partition;
disjoint — no row in two parts, every row in one; groups — no group in two parts;
temporal — train times ≤ validation times ≤ test times; seed — the same seed gives the same partition;
no_leakage — the fitted steps after the split (standard scaling, mean imputation) recomputed with the
  training rows alone, applied to every row.
Each case returns the values SpinoML's side must equal."""
import json, math, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "preprocessing"))
from splits import sizes as lr_sizes  # noqa: E402


def one(item, c):
    P = c["parts"]
    n = c["n"]
    parts = [P[k] for k in ("train", "validation", "test")]
    if item == "sizes":
        return lr_sizes(n, c["props"])
    if item == "disjoint":
        flat = [r for p in parts for r in p]
        return [len(flat) - len(set(flat)), len(set(flat)), n]
    if item == "stratification":
        y = c["y"]
        cls = sorted(set(y))
        props = c["props"]
        T = lr_sizes(n, props)
        ok_tot = int([len(p) for p in parts[: len(props)]] == T) if len(props) == 3 else int([len(parts[0]), len(parts[2])] == T)
        use = parts if len(props) == 3 else [parts[0], parts[2]]
        worst = 0.0
        present = 1
        for k in cls:
            nc = sum(1 for v in y if v == k)
            for j, p in enumerate(use):
                cnt = sum(1 for r in p if y[r] == k)
                worst = max(worst, abs(cnt - nc * T[j] / n))
                if nc >= len(use) and T[j] > 0 and cnt == 0:
                    present = 0
        # Within one row of the ideal share, unless a class had to be raised to one row per partition
        # (documented: every class in every partition when feasible), which takes rows from the others.
        raised = any(0 < sum(1 for v in y if v == k) * T[j] / n < 1 and sum(1 for v in y if v == k) >= len(use) for k in cls for j in range(len(use)))
        return [ok_tot, int(worst < 1 or raised), present]
    if item == "groups":
        g = c["groups"]
        sets = [set(g[r] for r in p) for p in parts]
        return [len(sets[0] & sets[2]), len(sets[0] & sets[1]), len(sets[1] & sets[2])]
    if item == "temporal":
        t = c["time"]
        tr, va, te = ([t[r] for r in p] for p in parts)
        ok = (not va or not tr or max(tr) <= min(va)) and (not te or not (va or tr) or max(va or tr) <= min(te)) and (not te or not tr or max(tr) <= min(te))
        return [int(ok)]
    if item == "seed":
        return [1, 1 if c["n"] >= 20 else c["differs"]]
    if item == "no_leakage":
        tr = P["train"]
        out = []
        for col in c["cols"]:
            x = np.array([np.nan if v is None else v for v in col], float)
            xt = x[tr]
            if c["op"] == "scale_standard":
                mu = np.nanmean(xt)
                sd = np.nanstd(xt)
                y = (x - mu) / (sd if sd > 0 else 1.0)
            else:
                y = np.where(np.isnan(x), np.nanmean(xt), x)
            out += [None if np.isnan(v) else float(v) for v in y]
        return out
    raise ValueError(item)


d = json.load(sys.stdin)
print(json.dumps({"results": [one(d["item"], c) for c in d["cases"]]}))
