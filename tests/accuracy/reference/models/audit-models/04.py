
import json, sys
import numpy as np
from sklearn.tree import DecisionTreeRegressor
p = json.loads(sys.stdin.read())
X = np.asarray(p["X"], dtype=np.float64).reshape(-1, 1)
t = DecisionTreeRegressor(min_impurity_decrease=p["mid"], random_state=0).fit(X, p["y"])
Q = np.asarray(p["Q"], dtype=np.float64).reshape(-1, 1)
print(json.dumps({"pred": t.predict(Q).tolist(), "nodes": int(t.tree_.node_count)}))
