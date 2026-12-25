"""Regression and classification metrics against scikit-learn 1.6.1 / SciPy / exact formulas
(Proving scientific accuracy §3.6). Payload: {"cases": [{task, ids, yTrue, yPred, proba (n·k, row-major),
k, lower, upper, nModelFeatures, params: {id: {...}}}]}. Output: {"results": [{id: value | null}]}.
A metric that scikit-learn refuses (raises) or returns as NaN / ±inf is null, as SpinoML reports it undefined.

Conventions that follow SpinoML's documented semantics (src/metrics/specs.ts):
- the classes are 0..k−1 (the model's classes): labels=range(k) where scikit-learn takes labels;
- balanced accuracy, one-vs-rest AUC / AP (macro and weighted) average over the classes present in y_true;
  one-vs-one AUC over the pairs of classes present (scikit-learn's own formula, which it refuses to apply
  when a class is absent);
- R², adjusted R² and explained variance are undefined when y is constant (force_finite=False; scikit-learn's
  default replaces them with 0 or 1, a documented divergence);
- average precision is undefined when y has no positive row (scikit-learn warns and returns 0);
- MAPE in percent; WAPE = Σ|y − ŷ| / Σ|y|; ECE / MCE with M equal-width bins [b/M, (b+1)/M) (the last one
  closed), each confidence placed by exact rational arithmetic; top-1 confidence for multiclass, the
  class-1 probability against y for binary.
"""
import json, math, sys, warnings
from fractions import Fraction
import numpy as np
from scipy import stats
from sklearn import metrics as M
from sklearn.preprocessing import label_binarize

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


def ece_mce(correct, conf, nb):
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
    ece = []
    mce = 0.0
    for b in range(nb):
        if cnt[b] == 0:
            continue
        gap = abs(math.fsum(sc[b]) - math.fsum(sp[b])) / cnt[b]
        ece.append(cnt[b] / n * gap)
        mce = max(mce, gap)
    return math.fsum(ece), mce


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
                "adjusted_r2": lambda: 1 - (1 - M.r2_score(y, yp, force_finite=False)) * (len(y) - 1) / (len(y) - c["nModelFeatures"] - 1) if len(y) - c["nModelFeatures"] - 1 > 0 else float("nan"),
                "explained_variance": lambda: M.explained_variance_score(y, yp, force_finite=False),
                "median_absolute_error": lambda: M.median_absolute_error(y, yp),
                "max_error": lambda: M.max_error(y, yp),
                "mape": lambda: 100 * M.mean_absolute_percentage_error(y, yp) if np.all(y != 0) else float("nan"),
                "wape": lambda: np.sum(np.abs(y - yp)) / np.sum(np.abs(y)),
                "msle": lambda: M.mean_squared_log_error(y, yp),
                "rmsle": lambda: M.root_mean_squared_log_error(y, yp),
                "poisson_deviance": lambda: M.mean_poisson_deviance(y, yp),
                "gamma_deviance": lambda: M.mean_gamma_deviance(y, yp),
                "tweedie_deviance": lambda: M.mean_tweedie_deviance(y, yp, power=pa(i, "power", 1.5)),
                "pinball_loss": lambda: M.mean_pinball_loss(y, yp, alpha=pa(i, "alpha", 0.5)),
                "d2_absolute_error": lambda: M.d2_absolute_error_score(y, yp),
                "d2_pinball": lambda: M.d2_pinball_score(y, yp, alpha=pa(i, "alpha", 0.5)),
                "d2_tweedie": lambda: M.d2_tweedie_score(y, yp, power=pa(i, "power", 1)),
                "pearson_r": lambda: stats.pearsonr(y, yp).statistic,
                "spearman_rho": lambda: stats.spearmanr(y, yp).statistic,
                "interval_coverage": lambda: np.mean((np.array(c["lower"]) <= y) & (y <= np.array(c["upper"]))),
                "interval_width": lambda: np.mean(np.array(c["upper"]) - np.array(c["lower"])),
            }[i]
        else:
            yi = y.astype(int)
            pi = yp.astype(int) if yp is not None else None
            L = list(range(k))
            present = sorted(set(yi.tolist()))
            s1 = P[:, 1] if P is not None and k == 2 else None

            def ovr(weighted):
                if len(present) < 2:
                    return float("nan")
                v = [M.roc_auc_score((yi == a).astype(int), P[:, a]) for a in present]
                w = [np.sum(yi == a) for a in present]
                return np.average(v, weights=w if weighted else None)

            def ovo(weighted):
                if len(present) < 2:
                    return float("nan")
                if present == L:
                    return M.roc_auc_score(yi, P, multi_class="ovo", average="weighted" if weighted else "macro", labels=L)
                v, w = [], []
                for x in range(len(present)):
                    for z in range(x + 1, len(present)):
                        a, b = present[x], present[z]
                        m = (yi == a) | (yi == b)
                        v.append((M.roc_auc_score((yi[m] == a).astype(int), P[m, a]) + M.roc_auc_score((yi[m] == b).astype(int), P[m, b])) / 2)
                        w.append(np.mean(m))
                return np.average(v, weights=w if weighted else None)

            def ap(mode):
                if not np.any(label_binarize(yi, classes=L)):
                    return float("nan")
                if mode == "micro":
                    return M.average_precision_score(label_binarize(yi, classes=L), P, average="micro")
                v = [M.average_precision_score((yi == a).astype(int), P[:, a]) for a in present]
                return np.average(v, weights=[np.sum(yi == a) for a in present] if mode == "weighted" else None)

            def calib():
                if k == 2:
                    return y.tolist(), s1.tolist()
                best = np.argmax(P, axis=1)  # first maximum, as SpinoML
                return (best == yi).astype(float).tolist(), P[np.arange(len(yi)), best].tolist()

            g = {
                "accuracy": lambda: M.accuracy_score(yi, pi),
                "balanced_accuracy": lambda: M.balanced_accuracy_score(yi, pi),
                "specificity": lambda: M.recall_score(yi, pi, pos_label=0, average="binary", zero_division=0),
                "mcc": lambda: M.matthews_corrcoef(yi, pi),
                "cohen_kappa": lambda: M.cohen_kappa_score(yi, pi, labels=L),
                "kappa_quadratic": lambda: M.cohen_kappa_score(yi, pi, labels=L, weights="quadratic"),
                "jaccard": lambda: M.jaccard_score(yi, pi, labels=L, average="binary", zero_division=0),
                "log_loss": lambda: M.log_loss(yi, P, labels=L),
                "brier": lambda: M.brier_score_loss(yi, s1, pos_label=1),
                "roc_auc": lambda: M.roc_auc_score(yi, s1),
                "average_precision": lambda: M.average_precision_score(yi, s1) if np.any(yi == 1) else float("nan"),
                "roc_auc_ovr": lambda: ovr(False),
                "roc_auc_ovr_weighted": lambda: ovr(True),
                "roc_auc_ovo": lambda: ovo(False),
                "roc_auc_ovo_weighted": lambda: ovo(True),
                "average_precision_macro": lambda: ap("macro"),
                "average_precision_weighted": lambda: ap("weighted"),
                "average_precision_micro": lambda: ap("micro"),
                "top_k_accuracy": lambda: M.top_k_accuracy_score(yi, P, k=pa(i, "k", 2), labels=L),
                "ece": lambda: ece_mce(*calib(), pa(i, "nBins", 10))[0],
                "mce": lambda: ece_mce(*calib(), pa(i, "nBins", 10))[1],
            }
            for what, fn in (("precision", M.precision_score), ("recall", M.recall_score), ("f1", M.f1_score)):
                g[what] = (lambda fn: lambda: fn(yi, pi, labels=L, pos_label=1, average="binary", zero_division=0))(fn)
                for avg in ("macro", "weighted", "micro"):
                    g[f"{what}_{avg}"] = (lambda fn, avg: lambda: fn(yi, pi, labels=L, average=avg, zero_division=0))(fn, avg)
            f = g[i]
        out[i] = guarded(f)
    return out


d = json.load(sys.stdin)
print(json.dumps({"results": [one(c) for c in d["cases"]]}))
