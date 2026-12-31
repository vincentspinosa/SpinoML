import json, sys, numpy as np
from sklearn.model_selection import learning_curve
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.inspection import partial_dependence
d = json.loads(sys.stdin.read()); X = np.array(d["X"]); y = np.array(d["y"]); yb = np.array(d["yb"])
cv = [(np.array(s["train"]), np.array(s["test"])) for s in d["splits"]]
o = {}
sz, tr, te = learning_curve(LinearRegression(), X, y, cv=cv, train_sizes=np.linspace(0.1, 1, 5), scoring="r2", shuffle=False)
o["lc_sizes"] = sz.tolist(); o["lc_test"] = te.mean(1).tolist()
m = LinearRegression().fit(X, y)
p = partial_dependence(m, X, [0], grid_resolution=20, kind="average"); o["pd_grid"] = p["grid_values"][0].tolist(); o["pd_avg"] = p["average"][0].tolist()
p = partial_dependence(m, X, [2], kind="average"); o["pdc_grid"] = p["grid_values"][0].tolist(); o["pdc_avg"] = p["average"][0].tolist()
lm = LogisticRegression(tol=1e-12, max_iter=10000).fit(X, (yb == "yes").astype(int))
p = partial_dependence(lm, X, [1], grid_resolution=15, kind="average"); o["pl_grid"] = p["grid_values"][0].tolist(); o["pl_avg"] = p["average"][0].tolist()
print(json.dumps(o))
