import json, sys, numpy as np
from statsmodels.nonparametric.smoothers_lowess import lowess
from scipy import stats
d = json.loads(sys.stdin.read()); x = np.array(d["x"]); y = np.array(d["y"])
o = {}
o["lw"] = lowess(y, x, frac=2/3, it=3, delta=0.0)[:, 1].tolist()
o["lw2"] = lowess(y, x, frac=0.2, it=0, delta=0.0)[:, 1].tolist()
o["ols"] = np.polyfit(x, y, 1)[::-1].tolist()
m = y.mean(); se = stats.sem(y); lo, hi = stats.t.interval(0.9, len(y) - 1, loc=m, scale=se); o["ci"] = [m, se, lo, hi]
H, _, _ = np.histogram2d(x, y, bins=[7, 5], range=[[-6, 6], [-4, 10]]); o["h2"] = H.T.ravel().tolist()
gx = np.linspace(-3, 3, 9); gy = np.linspace(-2, 4, 7); hx, hy = 0.4, 0.7
K = np.array([[np.exp(-0.5 * (((a - x) / hx) ** 2 + ((b - y) / hy) ** 2)).sum() / (2 * np.pi * hx * hy * len(x)) for a in gx] for b in gy]); o["k2"] = K.ravel().tolist()
print(json.dumps(o))
