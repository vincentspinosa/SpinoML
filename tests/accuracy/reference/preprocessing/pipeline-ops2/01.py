
import json, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
d = json.loads(sys.stdin.read())
df = pd.DataFrame({k: pd.Series(v, dtype="float64" if k not in ("cat", "grp", "cls") else "object") for k, v in d["cols"].items()})
df["when"] = pd.to_datetime(pd.Series(d["dates"]), unit="ms")
tr = np.array(d["train"])
def out(o): print(json.dumps({k: [None if (x is None or (isinstance(x, float) and np.isnan(x))) else float(x) for x in v] for k, v in o.items()}))
