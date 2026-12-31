
import json, sys
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
p = json.loads(sys.stdin.read())
X = np.asarray(p["X"], dtype=np.float64).reshape(-1, 2)
y = np.asarray(p["y"])
g = GradientBoostingClassifier(n_estimators=1, random_state=0).fit(X, y)
print(json.dumps({"init": g._raw_predict_init(X[:1]).ravel().tolist()}))
