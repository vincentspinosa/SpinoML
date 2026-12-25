
import json, sys
import numpy as np
from sklearn.decomposition import PCA
p = json.loads(sys.stdin.read())
X = np.asarray(p["X"], dtype=np.float64).reshape(p["m"], p["n"])
k = min(X.shape) - (1 if X.shape[0] <= X.shape[1] else 0)  # drop the null direction of wide X
pca = PCA(n_components=k, svd_solver="full").fit(X)
print(json.dumps({"comp": pca.components_.ravel().tolist(), "scores": pca.transform(X).ravel().tolist()}))
