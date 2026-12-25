
import json, sys
import numpy as np
from sklearn.svm import SVC
p = json.loads(sys.stdin.read())
X = np.asarray(p["X"], dtype=np.float64)
y = np.asarray(p["y"])
clf = SVC(
    kernel=p["kernel"], C=p["C"], gamma=p["gamma"], degree=p["degree"],
    coef0=p["coef0"], shrinking=p["shrinking"], tol=p["tol"], max_iter=-1,
    decision_function_shape=p["shape"],
)
clf.fit(X, y)
dec = clf.decision_function(X)
if dec.ndim == 1:
  dec = dec.reshape(-1, 1)
print(json.dumps({
  "predictions": clf.predict(X).tolist(),
  "decision": dec.tolist(),
  "classes": clf.classes_.tolist(),
}))
