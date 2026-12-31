
import json, sys, math, numpy as np
d = json.loads(sys.stdin.read())
th = np.array(d["theta"]); m = np.zeros_like(th); v = np.zeros_like(th); lr, b1, b2, eps, wd = 0.01, 0.9, 0.999, 1e-8, d["wd"]
mu_prod = 1.0
for t, g in enumerate(d["grads"], start=1):
    g = np.array(g) + wd * th
    if d["name"] == "nadam":
        mu = b1 * (1 - 0.5 * 0.96 ** (t * 0.004)); mu_next = b1 * (1 - 0.5 * 0.96 ** ((t + 1) * 0.004))
        mu_prod *= mu
        m = b1 * m + (1 - b1) * g; v = b2 * v + (1 - b2) * g * g
        denom = np.sqrt(v / (1 - b2 ** t)) + eps
        th = th - lr * (1 - mu) / (1 - mu_prod) * g / denom - lr * mu_next / (1 - mu_prod * mu_next) * m / denom
    elif d["name"] == "radam":
        m = b1 * m + (1 - b1) * g; v = b2 * v + (1 - b2) * g * g
        mh = m / (1 - b1 ** t); rinf = 2 / (1 - b2) - 1; rt = rinf - 2 * t * b2 ** t / (1 - b2 ** t)
        if rt > 5:
            rect = math.sqrt((rt - 4) * (rt - 2) * rinf / ((rinf - 4) * (rinf - 2) * rt))
            th = th - mh * lr * math.sqrt(1 - b2 ** t) / (np.sqrt(v) + eps) * rect
        else:
            th = th - mh * lr
    else:
        m = b1 * m + (1 - b1) * g; v = np.maximum(b2 * v, np.abs(g) + eps)
        th = th - lr / (1 - b1 ** t) * m / v
print(json.dumps(th.tolist()))
