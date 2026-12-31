
import json, sys
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
p = json.loads(sys.stdin.read())
X = np.asarray(p["X"], dtype=np.float64)
y = np.asarray(p["y"], dtype=np.float64)
kw = dict(
  loss=p["loss"], n_estimators=p["n_estimators"], max_depth=p["max_depth"],
  learning_rate=p["learning_rate"], subsample=1.0, random_state=0,
)
if "alpha" in p: kw["alpha"] = p["alpha"]
g = GradientBoostingRegressor(**kw)
g.fit(X, y)
print(json.dumps({
  "init": float(g.init_.predict(X[:1])[0]),
  "predictions": g.predict(X).tolist(),
}))
