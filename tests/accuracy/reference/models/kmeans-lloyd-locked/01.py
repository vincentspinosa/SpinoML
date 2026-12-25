
import json, sys
import numpy as np
from sklearn.cluster._kmeans import _kmeans_single_lloyd
from sklearn.utils._openmp_helpers import _openmp_effective_n_threads
p = json.loads(sys.stdin.read())
X = np.asarray(p["X"], dtype=np.float64)
centers = np.asarray(p["centers"], dtype=np.float64)
sw = np.ones(X.shape[0], dtype=np.float64)
# tol already scaled by caller (absolute Frobenius on center shifts)
labels, inertia, centers_out, n_iter = _kmeans_single_lloyd(
  X, sw, centers, max_iter=p["max_iter"], tol=p["tol"],
  n_threads=_openmp_effective_n_threads(),
)
print(json.dumps({
  "labels": labels.tolist(),
  "centers": centers_out.ravel().tolist(),
  "inertia": float(inertia),
  "n_iter": int(n_iter),
}))
