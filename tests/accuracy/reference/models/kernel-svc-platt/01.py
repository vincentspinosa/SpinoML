
import json, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.svm import SVC
p = json.loads(sys.stdin.read())
X = np.asarray(p["X"], dtype=np.float64)
y = np.asarray(p["y"])
cw = p.get("class_weight")
if isinstance(cw, dict):
    cw = {int(k): float(v) for k, v in cw.items()}
sw = p.get("sample_weight")
sw = None if sw is None else np.asarray(sw, dtype=np.float64)
clf = SVC(
    kernel=p["kernel"], C=p["C"], gamma=p["gamma"], degree=p["degree"],
    coef0=p["coef0"], shrinking=p["shrinking"], tol=p["tol"], max_iter=-1,
    probability=True, random_state=0, class_weight=cw,
)
clf.fit(X, y, sample_weight=sw)
print(json.dumps({
  "probA": np.asarray(clf.probA_).reshape(-1).tolist(),
  "probB": np.asarray(clf.probB_).reshape(-1).tolist(),
  "proba": clf.predict_proba(X).tolist(),
  "classes": clf.classes_.tolist(),
}))
