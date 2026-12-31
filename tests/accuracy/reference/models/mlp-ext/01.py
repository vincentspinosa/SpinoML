
import json, sys, math, numpy as np
from scipy.special import erf, expit
d = json.loads(sys.stdin.read())
LAM, ALP = 1.0507009873554805, 1.6732632423543772
def act(k, x):
    x = np.asarray(x, dtype=float)
    if k == 0: return x
    if k == 1: return np.maximum(x, 0)
    if k == 2: return np.where(x > 0, x, 0.01 * x)
    if k == 3: return expit(x)
    if k == 4: return np.tanh(x)
    if k == 5: return np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
    if k == 6: return 0.5 * x * (1 + erf(x / math.sqrt(2)))
    if k == 7: return np.where(x > 0, LAM * x, LAM * ALP * np.expm1(np.minimum(x, 0)))
    if k == 8: return x * expit(x)
    if k == 9: return x * np.tanh(np.log1p(np.exp(x)))
    if k == 10: return np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20))))
    if k == 11: return np.where(x <= -3, 0.0, np.where(x >= 3, x, x * (x + 3) / 6))
    if k == 12: return np.clip(x, -1, 1)
    if k == 13: return x / (1 + np.abs(x))
def forward(params, widths, acts, X):
    off = 0; h = np.asarray(X, dtype=float)
    for L in range(len(widths) - 1):
        fi, fo = widths[L], widths[L + 1]
        W = np.array(params[off:off + fi * fo]).reshape(fo, fi); off += fi * fo
        b = np.array(params[off:off + fo]); off += fo
        z = h @ W.T + b
        h = z if L == len(widths) - 2 else act(acts[L], z)
    return h
