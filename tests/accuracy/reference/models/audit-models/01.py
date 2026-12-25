
import json, sys
import numpy as np
from sklearn.linear_model import LinearRegression
p = json.loads(sys.stdin.read())
X = np.asarray(p["X"], dtype=np.float64).reshape(-1, 3)
y = np.asarray(p["y"], dtype=np.float64)
lr = LinearRegression().fit(X, y)
print(json.dumps({"rank": int(lr.rank_), "pred": lr.predict(X).tolist()}))
