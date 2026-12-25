
import json, sys
import numpy as np
X = np.asarray(json.loads(sys.stdin.read())["X"]).reshape(-1, 4)
X = X - X.mean(axis=0)
print(json.dumps({"s": np.linalg.svd(X, compute_uv=False).tolist()}))
