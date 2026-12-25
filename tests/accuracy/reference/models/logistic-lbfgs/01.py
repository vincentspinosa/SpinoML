
import json, sys, warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
warnings.filterwarnings("ignore")
p = json.loads(sys.stdin.read())
X = np.asarray(p["X"], dtype=np.float64)
y = np.asarray(p["y"])
kw = dict(
  solver="lbfgs", C=p.get("C", 1.0), fit_intercept=True,
  tol=p.get("tol", 1e-4), max_iter=p.get("max_iter", 200),
)
mode = p.get("mode", "plain")
if mode == "ovr":
  # sklearn 1.10 dropped multi_class; OVR = OneVsRestClassifier wrapper
  g = OneVsRestClassifier(LogisticRegression(**kw))
  g.fit(X, y)
  coef = [e.coef_[0].tolist() for e in g.estimators_]
  intercept = [float(e.intercept_[0]) for e in g.estimators_]
  Xq = np.asarray(p["Xq"], dtype=np.float64)
  # sklearn's own outputs: predict_proba normalises the per-class
  # sigmoids to sum to 1 per row; predict = argmax.
  print(json.dumps({
    "coef": coef, "intercept": intercept,
    "proba": g.predict_proba(Xq).tolist(),
    "pred": g.predict(Xq).astype(float).tolist(),
  }))
else:
  g = LogisticRegression(**kw)
  g.fit(X, y)
  Xq = np.asarray(p["Xq"], dtype=np.float64)
  print(json.dumps({
    "coef": g.coef_.tolist(),
    "intercept": g.intercept_.tolist(),
    "proba": g.predict_proba(Xq).tolist(),
    "pred": g.predict(Xq).astype(float).tolist(),
  }))
