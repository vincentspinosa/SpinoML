"""Tree splitters (Proving scientific accuracy §3.2–3.3).
best: predictions of a weighted (tie-free) tree against sklearn.tree with the same sample weights.
random: statistical equivalence over 200 seeds — SpinoML's held-out scores (sent in the case) against
sklearn DecisionTree(splitter="random") over random_state 0…199: the standardized mean difference
(Welch) and a two-sample Kolmogorov–Smirnov test. Output [z, 0 when KS p ≥ 0.01 else ∞] — SpinoML's side is [0, 0], compared
as statistics (|z| ≤ 4 passes; a rejected KS test fails)."""
import json, math, sys
import numpy as np
from scipy import stats
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def one(item, c):
    X = np.array(c["X"], float)
    y = np.array(c["y"], float)
    tr = np.array(c["train"])
    te = np.array([i for i in range(len(y)) if i not in set(c["train"])])
    clf = c["clf"]
    M = DecisionTreeClassifier if clf else DecisionTreeRegressor
    if item == "best":
        m = M(max_depth=c["depth"], min_samples_leaf=c["leaf"], random_state=0).fit(X[tr], y[tr].astype(int) if clf else y[tr], sample_weight=np.array(c["w"])[tr])
        rows = tr
        return m.predict(X[rows]).astype(float).tolist()
    ref = []
    for s in range(len(c["spino"])):
        m = M(splitter="random", max_depth=c["depth"], min_samples_leaf=c["leaf"], random_state=s).fit(X[tr], y[tr].astype(int) if clf else y[tr])
        ref.append(m.score(X[te], y[te].astype(int) if clf else y[te]))
    # Rounded to 1e-9: shallow trees give few distinct partitions, and the same partition scored by SpinoML and by
    # scikit-learn can differ in the last bits; unrounded, KS would see each tie as a systematic offset.
    a, b = np.round(np.array(c["spino"]), 9), np.round(np.array(ref), 9)
    se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    z = (a.mean() - b.mean()) / se if se > 0 else 0.0
    ks = stats.ks_2samp(a, b).pvalue
    return [float(z), 0.0 if ks >= 0.01 else "inf"]


d = json.load(sys.stdin)
print(json.dumps({"results": [one(d["item"], c) for c in d["cases"]]}))
