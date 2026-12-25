
import json, sys
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, Normalizer
p = json.loads(sys.stdin.read())
X = np.asarray(p["X"], dtype=np.float64)
print(json.dumps({
  "standard": StandardScaler().fit_transform(X).ravel().tolist(),
  "minmax": MinMaxScaler(feature_range=(-1, 1)).fit_transform(X).ravel().tolist(),
  "robust": RobustScaler().fit_transform(X).ravel().tolist(),
  "l2": Normalizer(norm="l2").fit_transform(X).ravel().tolist(),
}))
