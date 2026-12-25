
import json, sys, pandas as pd
d = json.loads(sys.stdin.read())
df = pd.DataFrame({"g": d["g"], "val": d["v"]})
gb = df.groupby("g", sort=False)["val"]
o = {a: [float(x) for x in (gb.quantile(0.3) if a == "quantile" else gb.agg(a))] for a in d["aggs"]}
print(json.dumps(o))
