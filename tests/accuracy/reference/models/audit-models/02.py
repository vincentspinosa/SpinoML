
import json, sys
import numpy as np
from sklearn.naive_bayes import GaussianNB
p = json.loads(sys.stdin.read())
X = np.asarray(p["X"], dtype=np.float64).reshape(-1, 2)
y = np.asarray(p["y"])
g = GaussianNB(var_smoothing=0.01).fit(X, y)
Q = np.array([[5.0, 5.0], [4.0, 6.0], [0.5, 0.2]])
print(json.dumps({"var": g.var_.ravel().tolist(), "proba": g.predict_proba(Q).ravel().tolist()}))
