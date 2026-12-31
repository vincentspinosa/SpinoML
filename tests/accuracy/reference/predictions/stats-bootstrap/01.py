
import json, sys
import numpy as np
from scipy.stats._resampling import _bca_interval
d = json.loads(sys.stdin.read())
x = np.asarray(d["x"]); tb = np.asarray(d["tb"])
a1, a2, a = _bca_interval((x,), np.mean, -1, 0.025, tb, None)
print(json.dumps({
  "pct": np.percentile(tb, [2.5, 97.5]).tolist(),
  "bca": np.percentile(tb, [100 * float(a1), 100 * float(a2)]).tolist(),
  "a": float(a),
}))
