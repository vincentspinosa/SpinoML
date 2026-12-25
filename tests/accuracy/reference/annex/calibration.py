"""Calibration maps (Proving scientific accuracy §3.2): isotonic — sklearn IsotonicRegression(increasing=True,
out_of_bounds="clip") predictions; sigmoid — Platt's model P(y = 1 | f) = 1 / (1 + exp(A·f + B)) with the
smoothed targets of sklearn's _sigmoid_calibration ((N₊ + 1)/(N₊ + 2), 1/(N₋ + 2)), fitted to its exact
optimum by Newton's method (scikit-learn itself stops at L-BFGS-B's tolerance). Output: [A, B] then the
calibrated probabilities of the query scores."""
import json, math, sys
import numpy as np
from sklearn.isotonic import IsotonicRegression


def platt(f, y):
    f = np.asarray(f, float)
    y = np.asarray(y)
    npos, nneg = (y > 0).sum(), (y <= 0).sum()
    t = np.where(y > 0, (npos + 1.0) / (npos + 2.0), 1.0 / (nneg + 2.0))
    A, B = 0.0, math.log((nneg + 1.0) / (npos + 1.0))

    def loss(A, B):
        z = A * f + B
        # −[t·log σ(−z) + (1 − t)·log σ(z)], stably
        return float(np.sum(t * np.logaddexp(0, z) + (1 - t) * np.logaddexp(0, -z)))

    cur = loss(A, B)
    for _ in range(500):
        z = A * f + B
        p = 1 / (1 + np.exp(z))
        g = t - p
        gA, gB = np.sum(g * f), np.sum(g)
        w = p * (1 - p)
        H = np.array([[np.sum(w * f * f), np.sum(w * f)], [np.sum(w * f), np.sum(w)]])
        try:
            step = np.linalg.solve(H, [gA, gB])
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, [gA, gB], rcond=None)[0]
        s = 1.0
        while s > 1e-12:
            nl = loss(A - s * step[0], B - s * step[1])
            if nl <= cur + 1e-16 * abs(cur):
                break
            s /= 2
        A, B, cur = A - s * step[0], B - s * step[1], nl
        if max(abs(gA), abs(gB)) <= 1e-13 * max(1.0, cur) or max(abs(s * step[0]), abs(s * step[1])) <= 1e-16 * max(1, abs(A), abs(B)):
            break
    return A, B


def one(item, c):
    q = np.asarray(c["q"], float)
    if item == "isotonic":
        m = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(c["x"], c["y"], sample_weight=c.get("w"))
        return m.predict(q).tolist()
    A, B = platt(c["x"], c["y"])
    return [A, B] + (1 / (1 + np.exp(A * q + B))).tolist()


d = json.load(sys.stdin)
print(json.dumps({"results": [one(d["item"], c) for c in d["cases"]]}))
