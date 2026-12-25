"""Tree criteria (Proving scientific accuracy §3.1): the impurity of every node of SpinoML's grown tree,
recomputed in NumPy from the training rows that reach the node (routed through SpinoML's own splits, so
tie-breaking between equally good splits cannot matter), with scikit-learn's definitions:
gini 1 − Σp²; entropy −Σp·log₂p; squared_error weighted variance; absolute_error weighted mean |y − median|
(scikit-learn's weighted median: the first value whose cumulative weight reaches half); poisson the half
Poisson deviance mean(y·ln(y/ȳ) − y + ȳ). Weights multiply the rows. The formulas are checked against
scikit-learn itself: the root impurity must equal sklearn.tree's tree_.impurity[0]."""
import json, math, sys
import numpy as np
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def impurity(crit, y, w, k):
    W = w.sum()
    if crit in ("gini", "entropy"):
        p = np.array([w[y == c].sum() for c in range(k)]) / W
        if crit == "gini":
            return 1.0 - float(np.sum(p * p))
        p = p[p > 0]
        return float(-np.sum(p * np.log2(p)))
    mu = float(np.sum(w * y) / W)
    if crit == "squared_error":
        return float(np.sum(w * y * y) / W - mu * mu)
    if crit == "absolute_error":
        o = np.argsort(y, kind="mergesort")
        cw = np.cumsum(w[o])
        med = y[o][np.searchsorted(cw, W / 2.0)]
        return float(np.sum(w * np.abs(y - med)) / W)
    # poisson
    if mu <= 0:
        return 0.0
    t = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0)
    return float(np.sum(w * (t - y + mu)) / W)


def one(c):
    X = np.array(c["X"], float)
    y = np.array(c["y"], float)
    w = np.array(c["w"], float) if c.get("w") else np.ones(len(y))
    k = int(y.max()) + 1 if c["clf"] else 0
    crit = c["criterion"]
    # The formulas against scikit-learn: the root node impurity (no split choice involved).
    # (skipped where scikit-learn refuses the input: missing features, or Poisson with Σy = 0)
    if not np.isnan(X).any() and not (crit == "poisson" and y.sum() <= 0):
        m = (DecisionTreeClassifier if c["clf"] else DecisionTreeRegressor)(criterion=crit, max_depth=1, random_state=0).fit(X, y.astype(int) if c["clf"] else y, sample_weight=w)
        root = impurity(crit, y, w, k)
        if not abs(root - m.tree_.impurity[0]) <= 1e-12 * max(1, abs(root)) + 1e-14:
            raise AssertionError(f"reference formula {crit}: root {root} vs sklearn {m.tree_.impurity[0]}")
    out = []

    def walk(node, rows):
        f, thr, left, right = c["tree"][node]
        out.append(impurity(crit, y[rows], w[rows], k))
        if left >= 0:
            go = X[rows, f] <= thr
            walk(left, rows[go])
            walk(right, rows[~go])

    walk(c["root"], np.arange(len(y)))
    return out


d = json.load(sys.stdin)
print(json.dumps({"results": [one(c) for c in d["cases"]]}))
