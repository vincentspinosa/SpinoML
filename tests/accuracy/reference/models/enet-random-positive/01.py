
import json, sys, warnings
import numpy as np
from sklearn.linear_model import Lasso, ElasticNet
warnings.filterwarnings("ignore")
p = json.loads(sys.stdin.read())
X = np.asarray(p["X"], dtype=np.float64)
y = np.asarray(p["y"], dtype=np.float64)
kw = dict(
  alpha=p.get("alpha", 0.1), fit_intercept=True,
  tol=p.get("tol", 1e-6), max_iter=p.get("max_iter", 5000),
  selection=p.get("selection", "cyclic"), positive=p.get("positive", False),
)
if p.get("random_state") is not None:
  kw["random_state"] = p["random_state"]
if p.get("l1_ratio") is not None:
  g = ElasticNet(l1_ratio=p["l1_ratio"], **kw)
else:
  g = Lasso(**kw)
g.fit(X, y)
print(json.dumps({"coef": g.coef_.tolist(), "intercept": float(g.intercept_)}))
