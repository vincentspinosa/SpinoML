
import json, sys, numpy as np, pandas as pd
d = json.loads(sys.stdin.read())
l = pd.DataFrame({"k": d["lk"], "v": d["lv"]}); r = pd.DataFrame({"key": [float(x) for x in d["rk"]], "w": d["rw"]})
how = d["how"]
if how == "semi": o = l[l["k"].isin(r["key"])]
elif how == "anti": o = l[~l["k"].isin(r["key"])]
elif how == "cross": o = l.merge(r, how="cross")
else:
    if how == "full":  # SpinoML order: left rows in order, then unmatched right rows (pandas sorts the keys)
        o = pd.concat([l.merge(r, how="left", left_on="k", right_on="key"), r[~r["key"].isin(l["k"])]], ignore_index=True)
    else:
        o = l.merge(r, how=how, left_on="k", right_on="key", sort=False)
    o["k"] = o["k"].fillna(o["key"])
def lst(s): return [None if pd.isna(x) else float(x) for x in s]
res = {"k": lst(o["k"]), "v": lst(o["v"])}
if "w" in o: res["w"] = lst(o["w"])
print(json.dumps(res))
