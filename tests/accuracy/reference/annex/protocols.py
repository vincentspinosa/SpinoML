"""Evaluation protocols (Proving scientific accuracy §3.5.3): the splits SpinoML's experiments make, against
scikit-learn's splitters where the split is deterministic — KFold / StratifiedKFold unshuffled, GroupKFold,
LeaveOneOut, LeavePGroupsOut, TimeSeriesSplit, the temporal hold-out (largest-remainder sizes),
PredefinedSplit — and by properties where it is drawn (shuffled folds, hold-out, train / validation / test,
repeated K-fold): sizes, test folds disjoint and covering every row, the training part = the complement.
Encoding: per split, its test rows (sorted), −1, its training rows (sorted), −2."""
import json, os, sys
import numpy as np
from sklearn import model_selection as ms

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "preprocessing"))
from splits import sizes as lr_sizes  # noqa: E402


def enc(splits):
    out = []
    for tr, te in splits:
        out += sorted(int(i) for i in te) + [-1] + sorted(int(i) for i in tr) + [-2]
    return out


def kfold_sizes(n, k):
    return [n // k + (1 if f < n % k else 0) for f in range(k)]


def group_kfold(groups, k):
    """sklearn GroupKFold (1.6) with its tie order made explicit: argsort(sizes)[::-1] with a stable sort
    (numpy's default sort is stable only for small arrays)."""
    uniq, gi = np.unique(groups, return_inverse=True)
    sz = np.bincount(gi)
    order = np.argsort(sz, kind="stable")[::-1]
    load = np.zeros(k)
    g2f = np.zeros(len(uniq), int)
    for g in order:
        f = int(np.argmin(load))
        load[f] += sz[g]
        g2f[g] = f
    fold = g2f[gi]
    n = len(groups)
    return [(np.where(fold != f)[0], np.where(fold == f)[0]) for f in range(k)]


def one(item, c):
    n = c["n"]
    X = np.zeros((n, 1))
    p = c["protocol"]
    k = p.get("nFolds", 5)
    if item == "kfold" and not p.get("shuffle", True) or item == "leave_one_out" or item in ("group_kfold", "leave_p_groups_out", "time_series_cv", "stratified_kfold") and not p.get("shuffle", False):
        if item == "kfold":
            sp = ms.KFold(k).split(X)
        elif item == "stratified_kfold":
            sp = ms.StratifiedKFold(k).split(X, c["y"])
        elif item == "leave_one_out":
            sp = ms.LeaveOneOut().split(X)
        elif item == "group_kfold":
            sp = group_kfold(c["groups"], k)
        elif item == "leave_p_groups_out":
            sp = ms.LeavePGroupsOut(p.get("p", 1)).split(X, groups=c["groups"])
        else:
            sp = ms.TimeSeriesSplit(k).split(X)
        return enc(sp)
    if item == "temporal":
        tr, te = lr_sizes(n, [1 - p.get("test", 0.2), p.get("test", 0.2)])
        return enc([(range(tr), range(tr, n))])
    if item == "predefined":
        return enc([(s["train"], s["test"]) for s in c["splits"]])
    if item == "none":
        return list(range(n)) + [-2]
    # Drawn splits: properties of SpinoML's own splits (sent in c["got"]).
    got = c["got"]
    tests = [s["test"] for s in got]
    trains = [s["train"] for s in got]
    out = [len(got)]
    if item in ("kfold", "repeated_kfold", "stratified_kfold", "group_kfold"):
        reps = p.get("nRepeats", 3) if item == "repeated_kfold" else p.get("nRepeats", 1)
        for r in range(reps):
            fold_tests = tests[r * k:(r + 1) * k]
            flat = [i for t in fold_tests for i in t]
            out += [int(sorted(flat) == list(range(n)))]
            if item in ("kfold", "repeated_kfold"):
                out += sorted(kfold_sizes(n, k))
        out += [int(all(sorted(set(range(n)) - set(t)) == sorted(tr) for t, tr in zip(tests, trains)))]
        return out
    # hold-out / train-val-test: sizes, disjoint, covering
    props = [1 - p.get("test", 0.2), p.get("test", 0.2)] if item == "holdout" else [1 - p.get("validation", 0.15) - p.get("test", 0.15), p.get("validation", 0.15), p.get("test", 0.15)]
    sz = lr_sizes(n, props)
    out += [sz[0], sum(sz[1:])]
    rows = trains[0] + [i for t in c["evalRows"] for i in t]
    out += [int(sorted(rows) == list(range(n)))]
    return out


d = json.load(sys.stdin)
print(json.dumps({"results": [one(d["item"], c) for c in d["cases"]]}))
