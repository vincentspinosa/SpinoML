
import json, sys
from scipy import stats
d = json.loads(sys.stdin.read())
t = stats.kendalltau(d["x"], d["y"], method="asymptotic")
print(json.dumps({"tau": float(t.statistic), "p": float(t.pvalue)}))
