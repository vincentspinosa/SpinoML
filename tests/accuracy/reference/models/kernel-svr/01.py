
import json, sys
import numpy as np
from sklearn.svm import SVR
p = json.loads(sys.stdin.read())
X = np.asarray(p["X"], dtype=np.float64)
y = np.asarray(p["y"], dtype=np.float64)
clf = SVR(
    kernel=p["kernel"], C=p["C"], epsilon=p["epsilon"], gamma=p["gamma"],
    degree=p["degree"], coef0=p["coef0"], shrinking=p["shrinking"],
    tol=p["tol"], max_iter=-1,
)
clf.fit(X, y)
print(json.dumps({
  "predictions": clf.predict(X).tolist(),
  "n_iter": int(clf.n_iter_),
}))
