
import json, sys, warnings
import numpy as np
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier, NearestNeighbors
warnings.filterwarnings("ignore")
p = json.loads(sys.stdin.read())
X = np.asarray(p["X"], dtype=np.float64)
Xq = np.asarray(p["Xq"], dtype=np.float64)
alg = p["algorithm"]
k = int(p["k"])
leaf = int(p.get("leaf_size", 30))
nn = NearestNeighbors(n_neighbors=k, algorithm=alg, leaf_size=leaf, metric="euclidean")
nn.fit(X)
d, ind = nn.kneighbors(Xq)
out = {"indices": ind.tolist(), "distances": d.tolist(), "pred": []}
if p.get("task") == "regress":
  y = np.asarray(p["y"], dtype=np.float64)
  g = KNeighborsRegressor(n_neighbors=k, algorithm=alg, leaf_size=leaf, metric="euclidean", weights=p.get("weights","uniform"))
  g.fit(X, y)
  out["pred"] = g.predict(Xq).tolist()
elif p.get("task") == "classify":
  y = np.asarray(p["y"], dtype=np.int64)
  g = KNeighborsClassifier(n_neighbors=k, algorithm=alg, leaf_size=leaf, metric="euclidean", weights=p.get("weights","uniform"))
  g.fit(X, y)
  out["pred"] = g.predict(Xq).astype(float).tolist()
print(json.dumps(out))
