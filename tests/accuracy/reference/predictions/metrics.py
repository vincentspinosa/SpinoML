"""Regression and classification metrics against scikit-learn 1.6.1 and exact formulas.
Payload: {"cases": [{task, ids, yTrue, yPred, proba (n·k, row-major), k, params: {id: {...}}}]}.
Output: {"results": [{id: value | null}]}. A metric that scikit-learn refuses (raises) or returns as
NaN / ±inf is null, as SpinoML reports it undefined.

Conventions that follow SpinoML's documented semantics (src/metrics/specs.ts):
- the classes are 0..k−1 (the model's classes): labels=range(k) where scikit-learn takes labels;
- balanced accuracy and one-vs-rest AUC average over the classes present in y_true;
- R² is undefined when y is constant (force_finite=False; scikit-learn's default replaces it with 0 or 1,
  a documented divergence);
- average precision is undefined when y has no positive row (scikit-learn warns and returns 0);
- MAPE in percent; ECE with M equal-width bins [b/M, (b+1)/M) (the last one closed), each confidence placed
  by exact rational arithmetic; top-1 confidence for multiclass, the class-1 probability against y for binary.
"""
import json, math, sys, warnings
from fractions import Fraction
import numpy as np
from sklearn import metrics as M

warnings.filterwarnings("ignore")


def fin(v):
    try:
        v = float(v)
    except Exception:
        return None
    return v if math.isfinite(v) else None


def guarded(f):
    try:
        return fin(f())
    except Exception:
        return None


def ece(correct, conf, nb):
    cnt = [0] * nb
    sc = [[] for _ in range(nb)]
    sp = [[] for _ in range(nb)]
    for c, p in zip(correct, conf):
        if not (0 <= p <= 1):
            raise ValueError("confidence outside [0, 1]")
        b = min(int(math.floor(Fraction(p) * nb)), nb - 1)
        cnt[b] += 1
        sc[b].append(c)
        sp[b].append(p)
    n = len(conf)
    return math.fsum(cnt[b] / n * abs(math.fsum(sc[b]) - math.fsum(sp[b])) / cnt[b] for b in range(nb) if cnt[b])


def one(c):
    task = c["task"]
    y = np.array(c["yTrue"], dtype=float)
    yp = np.array(c["yPred"], dtype=float) if c.get("yPred") is not None else None
    k = c.get("k") or 2
    P = np.array(c["proba"], dtype=float).reshape(len(y), k) if c.get("proba") is not None else None
    par = c.get("params") or {}
    pa = lambda i, key, d: (par.get(i) or {}).get(key, d)
    out = {}
    for i in c["ids"]:
        if task == "regression":
            f = {
                "mae": lambda: M.mean_absolute_error(y, yp),
                "mse": lambda: M.mean_squared_error(y, yp),
                "rmse": lambda: M.root_mean_squared_error(y, yp),
                "r2": lambda: M.r2_score(y, yp, force_finite=False),
                "median_absolute_error": lambda: M.median_absolute_error(y, yp),
                "max_error": lambda: M.max_error(y, yp),
                "mape": lambda: 100 * M.mean_absolute_percentage_error(y, yp) if np.all(y != 0) else float("nan"),
            }[i]
        else:
            yi = y.astype(int)
            pi = yp.astype(int) if yp is not None else None
            L = list(range(k))
            present = sorted(set(yi.tolist()))
            s1 = P[:, 1] if P is not None and k == 2 else None

            def ovr():
                if len(present) < 2:
                    return float("nan")
                return np.average([M.roc_auc_score((yi == a).astype(int), P[:, a]) for a in present])

            def calib():
                if k == 2:
                    return y.tolist(), s1.tolist()
                best = np.argmax(P, axis=1)  # first maximum, as SpinoML
                return (best == yi).astype(float).tolist(), P[np.arange(len(yi)), best].tolist()

            g = {
                "accuracy": lambda: M.accuracy_score(yi, pi),
                "balanced_accuracy": lambda: M.balanced_accuracy_score(yi, pi),
                "mcc": lambda: M.matthews_corrcoef(yi, pi),
                "log_loss": lambda: M.log_loss(yi, P, labels=L),
                "brier": lambda: M.brier_score_loss(yi, s1, pos_label=1),
                "roc_auc": lambda: M.roc_auc_score(yi, s1),
                "average_precision": lambda: M.average_precision_score(yi, s1) if np.any(yi == 1) else float("nan"),
                "roc_auc_ovr": ovr,
                "ece": lambda: ece(*calib(), pa(i, "nBins", 10)),
            }
            for what, fn in (("precision", M.precision_score), ("recall", M.recall_score), ("f1", M.f1_score)):
                g[what] = (lambda fn: lambda: fn(yi, pi, labels=L, pos_label=1, average="binary", zero_division=0))(fn)
                for avg in ("macro", "weighted"):
                    g[f"{what}_{avg}"] = (lambda fn, avg: lambda: fn(yi, pi, labels=L, average=avg, zero_division=0))(fn, avg)
            f = g[i]
        out[i] = guarded(f)
    return out


d = json.load(sys.stdin)
print(json.dumps({"results": [one(c) for c in d["cases"]]}))
