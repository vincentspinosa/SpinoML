
import json, sys, warnings
import numpy as np
from sklearn.decomposition import PCA
warnings.filterwarnings("ignore")
X = np.asarray(json.loads(sys.stdin.read()), dtype=np.float64)
g = PCA(n_components="mle", svd_solver="full")
g.fit(X)
print(json.dumps({
  "n_components": int(g.n_components_),
  "noise_variance": float(g.noise_variance_),
  "explained_variance": g.explained_variance_.tolist(),
}))
