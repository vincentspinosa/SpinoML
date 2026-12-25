import json, sys, numpy as np
d = json.loads(sys.stdin.read()); T = np.array(d["tr"]); Xn = np.array(d["xn"])
mu = T.mean(0); C = np.cov(T.T, ddof=1); Ci = np.linalg.inv(C)
d2 = np.einsum("ij,jk,ik->i", Xn - mu, Ci, Xn - mu); ref = np.einsum("ij,jk,ik->i", T - mu, Ci, T - mu)
print(json.dumps({"d2": d2.tolist(), "pct": [100 * float(np.mean(ref <= v)) for v in d2]}))
