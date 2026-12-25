
import json, sys
import numpy as np
from sklearn.preprocessing import QuantileTransformer
p = json.loads(sys.stdin.read())
tr = np.asarray(p["train"], dtype=np.float64).reshape(-1, 1)
q = np.asarray(p["query"], dtype=np.float64).reshape(-1, 1)
out = {}
for dist in ("normal", "uniform"):
  qt = QuantileTransformer(n_quantiles=20, output_distribution=dist).fit(tr)
  # With n_quantiles == n_samples the type-7 quantiles are exactly the sorted
  # sample; np.percentile returns them with float noise (e.g. 6.9999999999999964
  # for 7), which changes tie handling. Use the exact values so the test checks
  # sklearn's transform logic (forward/backward interpolation, clipping).
  qt.quantiles_ = np.sort(tr, axis=0)
  out[dist] = qt.transform(q).ravel().tolist()
print(json.dumps(out))
