
import json, sys
import numpy as np
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
p = json.loads(sys.stdin.read())
X = np.asarray(p["X"], dtype=np.float64)
y = np.asarray(p["y"])
kw = dict(
  criterion=p["criterion"], splitter=p.get("splitter","best"),
  max_depth=p.get("max_depth"), ccp_alpha=p.get("ccp_alpha", 0.0),
  random_state=0,
)
if p["task"]=="regressor":
  clf = DecisionTreeRegressor(**{k:v for k,v in kw.items() if v is not None or k=="ccp_alpha"})
else:
  clf = DecisionTreeClassifier(**{k:v for k,v in kw.items() if v is not None or k=="ccp_alpha"})
clf.fit(X,y)
print(json.dumps({
  "predictions": clf.predict(X).tolist(),
  "node_count": int(clf.tree_.node_count),
  "impurity0": float(clf.tree_.impurity[0]),
}))
