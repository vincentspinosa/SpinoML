
import json, sys
import numpy as np
from sklearn.decomposition import PCA
X = np.asarray(json.loads(sys.stdin.read())["X"]).reshape(-1, 3)
p = PCA(n_components=1).fit(X)
print(json.dumps({"mse": float(np.mean((X - p.inverse_transform(p.transform(X))) ** 2))}))
