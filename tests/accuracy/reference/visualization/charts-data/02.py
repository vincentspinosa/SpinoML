import json, sys, numpy as np, pandas as pd
d = json.loads(sys.stdin.read())
ct = pd.crosstab(pd.Series(d["c"]), pd.Series(d["d"])).loc[d["rows"], d["cols"]]
y = np.array(d["y"]); c = np.array(d["c"])
print(json.dumps({"ct": ct.values.tolist(), "q": [np.percentile(y[c == g], [25, 50, 75]).tolist() for g in d["groups"]]}))
