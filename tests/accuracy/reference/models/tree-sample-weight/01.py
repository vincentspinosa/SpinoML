
import json, sys
import numpy as np
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
p = json.loads(sys.stdin.read())
X = np.asarray(p["X"], dtype=np.float64)
y = np.asarray(p["y"], dtype=np.float64)
w = np.asarray(p["sample_weight"], dtype=np.float64) if p.get("sample_weight") is not None else None
kw = dict(
  criterion=p["criterion"], max_depth=p.get("max_depth"),
  min_samples_split=2, min_samples_leaf=1, min_impurity_decrease=0.0,
  ccp_alpha=0.0, random_state=0, splitter="best",
)
if p["task"] == "regressor":
  g = DecisionTreeRegressor(**kw)
else:
  if "class_weight" in p and p["class_weight"] is not None:
    kw["class_weight"] = p["class_weight"]
  g = DecisionTreeClassifier(**kw)
g.fit(X, y, sample_weight=w)
print(json.dumps({
  "predictions": g.predict(X).astype(float).tolist(),
  "impurity0": float(g.tree_.impurity[0]),
}))
