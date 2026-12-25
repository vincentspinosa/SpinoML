"""Kernels and distances evaluated from their definitions (sklearn.metrics.pairwise / scipy.spatial.distance
formulas, sums by math.fsum — scikit-learn's rbf_kernel expands ‖x − y‖² = x² + y² − 2xy, which cancels).
Kernel case: {"kernel", "S": support rows, "Q": query rows, "gamma", "degree", "coef0", "X": rows for γ='scale'}
→ the |S| × |Q| matrix, row by row (and γ 'scale' last when X is given).
Distance case: {"metric", "p", "T": training rows, "Q": query rows} → per query, the distances to every training
row sorted ascending."""
import json, math, sys
import numpy as np


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


def kern(k, x, y, g, d, c0):
    if k == "linear":
        return dot(x, y)
    if k == "rbf":
        return math.exp(-g * math.fsum((u - v) ** 2 for u, v in zip(x, y)))
    if k == "poly":
        return (g * dot(x, y) + c0) ** d
    return math.tanh(g * dot(x, y) + c0)


def dist(m, p, x, y):
    if m in ("euclidean",) or (m == "minkowski" and p == 2):
        return math.sqrt(math.fsum((u - v) ** 2 for u, v in zip(x, y)))
    if m == "manhattan" or (m == "minkowski" and p == 1):
        return math.fsum(abs(u - v) for u, v in zip(x, y))
    if m == "chebyshev":
        return max(abs(u - v) for u, v in zip(x, y))
    if m == "minkowski":
        return math.fsum(abs(u - v) ** p for u, v in zip(x, y)) ** (1 / p)
    # cosine (sklearn cosine_distances: a zero vector has similarity 0 with everything)
    nx = math.sqrt(dot(x, x))
    ny = math.sqrt(dot(y, y))
    if nx == 0 or ny == 0:
        return 1.0
    return 1.0 - dot(x, y) / (nx * ny)


def one(item, c):
    if "kernel" in c:
        out = [kern(c["kernel"], s, q, c["gamma"], c["degree"], c["coef0"]) for s in c["S"] for q in c["Q"]]
        if c.get("X") is not None:
            X = np.array(c["X"], float)
            out.append(1.0 / (X.shape[1] * X.var()))
        return out
    out = []
    for q in c["Q"]:
        out += sorted(dist(c["metric"], c["p"], t, q) for t in c["T"])
    return out


d = json.load(sys.stdin)
print(json.dumps({"results": [one(d["item"], c) for c in d["cases"]]}))
