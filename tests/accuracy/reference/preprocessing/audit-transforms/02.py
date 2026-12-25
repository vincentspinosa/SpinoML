
import json, sys
import numpy as np
from sklearn.preprocessing import PowerTransformer
x = np.asarray(json.loads(sys.stdin.read())["x"], dtype=np.float64).reshape(-1, 1)
pt = PowerTransformer(method="yeo-johnson", standardize=False).fit(x)
print(json.dumps({"lam": float(pt.lambdas_[0])}))
