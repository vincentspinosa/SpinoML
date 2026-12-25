
import json, sys
import numpy as np
from scipy import stats
from scipy.stats.contingency import association
d = json.loads(sys.stdin.read())
x, y, g, T = np.array(d["x"]), np.array(d["y"]), np.array(d["g"]), np.array(d["T"])
c2 = stats.chi2_contingency(T, correction=False)
print(json.dumps({
  "pe": list(map(float, stats.pearsonr(x, y))),
  "sp": list(map(float, stats.spearmanr(x, y))),
  "kt": list(map(float, stats.kendalltau(x, y, method="asymptotic"))),
  "pb": list(map(float, stats.pointbiserialr(g, y))),
  "cv": [float(association(T, method="cramer")), float(c2[0]), float(c2[1])],
  "rk": stats.rankdata(x).tolist(),
}))
