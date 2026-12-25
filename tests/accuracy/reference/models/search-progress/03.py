import json, sys, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, KFold
d = json.loads(sys.stdin.read()); X = np.array(d["X"]); y = np.array(d["y"])
acc, best = [], []
for f in d["outer"]:
    tr, te = np.array(f["train"]), np.array(f["test"])
    m = GridSearchCV(LogisticRegression(tol=1e-10, max_iter=2000), {"C": [0.01, 0.3, 10]}, cv=KFold(4)).fit(X[tr], y[tr])
    acc.append(m.score(X[te], y[te])); best.append(m.best_params_["C"])
print(json.dumps({"acc": acc, "best": best}))
