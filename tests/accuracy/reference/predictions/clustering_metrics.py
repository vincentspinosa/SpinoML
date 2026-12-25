#!/usr/bin/env python3
"""
Reference for SpinoML's clustering metrics: sklearn.metrics.

stdin:  {"metrics": [ids], "cases": [{"corpus": name | null, "features": [cols] | null, "X": [[...]] | null,
                                      "yTrue": [...], "yPred": [...]}]}
stdout: {"results": [{id: value | null}], "exact": [{id: value | null}] (when the case asks), "versions": {...}}

Internal metrics (silhouette, Calinski–Harabasz, Davies–Bouldin) are computed on the rows whose
predicted label is not −1 (noise), as SpinoML documents. External metrics compare the two label
vectors as they are (−1 is an ordinary label). A metric scikit-learn refuses (ValueError, e.g. one
cluster) is null: SpinoML must report it as undefined too.

With "exact": true, the internal metrics are also computed in 60-digit decimal arithmetic (Python's
decimal module) from their definitions, then rounded once to float64. That value decides which side
is right when scikit-learn's float64 result and SpinoML's differ (Proving scientific accuracy §3.1.3).
"""
import json
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import sklearn
from sklearn import metrics as M

from common import column, emit
from decimal import Decimal, getcontext

getcontext().prec = 60


def _groups(X, yp):
    keep = [i for i in range(len(yp)) if yp[i] != -1]
    labels = sorted(set(int(yp[i]) for i in keep))
    pts = [[Decimal(repr(float(v))) for v in X[i]] for i in keep]
    lab = [int(yp[i]) for i in keep]
    return pts, lab, labels


def _dist(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b)).sqrt()


def exact_internal(X, yp):
    pts, lab, labels = _groups(X, yp)
    n, k = len(pts), len(labels)
    if k < 2 or k > n - 1:
        return {"silhouette": None, "calinski_harabasz": None, "davies_bouldin": None}
    d = len(pts[0])
    members = {c: [p for p, l in zip(pts, lab) if l == c] for c in labels}
    cent = {c: [sum(p[j] for p in members[c]) / len(members[c]) for j in range(d)] for c in labels}
    # Silhouette (Rousseeuw): s = 0 for a point alone in its cluster.
    s_sum = Decimal(0)
    for p, l in zip(pts, lab):
        if len(members[l]) == 1:
            continue
        a = sum(_dist(p, q) for q in members[l]) / (len(members[l]) - 1)
        b = min(sum(_dist(p, q) for q in members[c]) / len(members[c]) for c in labels if c != l)
        m = max(a, b)
        s_sum += (b - a) / m if m > 0 else Decimal(0)
    sil = s_sum / n
    # Calinski–Harabasz: [tr(B)/(k−1)] / [tr(W)/(n−k)]; 1.0 when W = 0 (sklearn).
    mean = [sum(p[j] for p in pts) / n for j in range(d)]
    B = sum(len(members[c]) * sum((cent[c][j] - mean[j]) ** 2 for j in range(d)) for c in labels)
    W = sum(sum((p[j] - cent[l][j]) ** 2 for j in range(d)) for p, l in zip(pts, lab))
    ch = Decimal(1) if W == 0 else (B * (n - k)) / (W * (k - 1))
    # Davies–Bouldin (sklearn): 0 when every scatter or every centroid distance is 0.
    S = {c: sum(_dist(p, cent[c]) for p in members[c]) / len(members[c]) for c in labels}
    if all(v == 0 for v in S.values()) or all(_dist(cent[a], cent[b]) == 0 for a in labels for b in labels if a != b):
        db = Decimal(0)
    else:
        tot = Decimal(0)
        for a in labels:
            best = None
            for b in labels:
                if a == b:
                    continue
                dab = _dist(cent[a], cent[b])
                r = (S[a] + S[b]) / dab if dab != 0 else None
                if r is not None and (best is None or r > best):
                    best = r
            tot += best if best is not None else Decimal(0)
        db = tot / k
    return {"silhouette": float(sil), "calinski_harabasz": float(ch), "davies_bouldin": float(db)}

INTERNAL = {"silhouette": M.silhouette_score, "calinski_harabasz": M.calinski_harabasz_score, "davies_bouldin": M.davies_bouldin_score}
EXTERNAL = {"ari": M.adjusted_rand_score, "ami": M.adjusted_mutual_info_score, "nmi": M.normalized_mutual_info_score, "homogeneity": M.homogeneity_score, "completeness": M.completeness_score, "v_measure": M.v_measure_score, "fowlkes_mallows": M.fowlkes_mallows_score}


def main():
    payload = json.load(sys.stdin)
    out = []
    exacts = []
    for c in payload["cases"]:
        yt = np.array(c["yTrue"])
        yp = np.array(c["yPred"])
        X = None
        if c.get("corpus"):
            X = np.column_stack([column(c["corpus"], k) for k in c["features"]])
        elif c.get("X") is not None:
            X = np.array(c["X"], dtype=float)
        r = {}
        for m in payload["metrics"]:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    if m in INTERNAL:
                        keep = yp != -1
                        r[m] = float(INTERNAL[m](X[keep], yp[keep]))
                    else:
                        r[m] = float(EXTERNAL[m](yt, yp))
            except ValueError:
                r[m] = None
        out.append(r)
        if c.get("exact"):
            exacts.append(exact_internal(X, yp))
    emit({"results": out, "exact": exacts, "versions": {"numpy": np.__version__, "scikit-learn": sklearn.__version__}})


if __name__ == "__main__":
    main()
