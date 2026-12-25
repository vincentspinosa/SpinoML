
import json, sys
import numpy as np
from sklearn.svm import SVC
p = json.loads(sys.stdin.read())
X = np.asarray(p["X"], dtype=np.float64)
y = np.asarray(p["y"])
clf = SVC(
    kernel=p["kernel"], C=p["C"], gamma=p["gamma"], degree=p["degree"],
    coef0=p["coef0"], shrinking=p["shrinking"], tol=p["tol"], max_iter=-1,
)
clf.fit(X, y)
print(json.dumps({
  "decision": clf.decision_function(X).tolist(),
  "predictions": clf.predict(X).tolist(),
  "n_iter": int(clf.n_iter_[0]),
}))
