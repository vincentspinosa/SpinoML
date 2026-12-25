"""A row exactly on a split threshold goes left (x ≤ threshold), as in scikit-learn. Thresholds are midpoints
of training values chosen exactly representable in float32, so scikit-learn's float32 cast changes nothing.
Added after the mutation run: no case predicted a value equal to a threshold."""
import json, sys
import numpy as np
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor

d = json.loads(sys.stdin.read())
out = []
for c in d["cases"]:
    X, y, Q = np.array(c["X"]), np.array(c["y"]), np.array(c["Q"])
    if c["kind"] == "reg":
        m = DecisionTreeRegressor(max_depth=c["depth"], random_state=0).fit(X, y)
    else:
        m = DecisionTreeClassifier(max_depth=c["depth"], random_state=0).fit(X, y.astype(int))
    out.append(m.predict(Q).astype(float).tolist())
print(json.dumps(out))
