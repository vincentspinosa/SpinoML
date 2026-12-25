
import json, sys
import numpy as np
from scipy import stats
x = np.asarray(json.loads(sys.stdin.read())["x"], dtype=np.float64)
print(json.dumps({"lam": float(stats.boxcox(x)[1])}))
