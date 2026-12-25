
import json, sys, warnings
import numpy as np
from scipy import stats
from statsmodels.stats.diagnostic import normal_ad, lilliefors
warnings.filterwarnings("ignore")
S = json.loads(sys.stdin.read())
out = {}
for k, v in S.items():
  x = np.asarray(v, dtype=np.float64)
  d = {"sw": list(map(float, stats.shapiro(x)))}
  if len(x) >= 8:
    d["k2"] = list(map(float, stats.normaltest(x)))
    d["ad"] = list(map(float, normal_ad(x)))
  if len(x) >= 4:
    d["lf"] = list(map(float, lilliefors(x, pvalmethod="approx")))
  d["jb"] = list(map(float, stats.jarque_bera(x)))
  out[k] = d
print(json.dumps(out))
