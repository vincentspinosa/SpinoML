import json, sys, numpy as np
from sklearn.isotonic import IsotonicRegression as I
d = json.loads(sys.stdin.read()); x, y, w, gr = (np.array(d[k]) for k in ("x", "y", "w", "g"))
m = I(out_of_bounds="clip").fit(x, y, sample_weight=w); m2 = I(out_of_bounds="clip").fit(x, y)
print(json.dumps({"tx": m.X_thresholds_.tolist(), "ty": m.y_thresholds_.tolist(), "p": m.predict(gr).tolist(), "tx2": m2.X_thresholds_.tolist(), "p2": m2.predict(gr).tolist()}))
