
import json, sys, numpy as np, pandas as pd
d = json.loads(sys.stdin.read())
x = pd.Series(d["x"], dtype=float); y = pd.Series(d["y"], dtype=float); z = pd.Series(d["z"], dtype=float)
cat = pd.Series(d["cat"], dtype=object)
def ra(fn): return [None if pd.isna(v) else float(v) for v in fn]
o = {{expr}}
print(json.dumps(ra(o)))
