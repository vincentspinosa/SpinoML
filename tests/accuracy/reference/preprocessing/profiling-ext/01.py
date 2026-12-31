
import json, sys, warnings, numpy as np, pandas as pd, scipy.stats as st
warnings.filterwarnings("ignore")
d = json.loads(sys.stdin.read())
df = pd.DataFrame({"a": pd.Series(d["a"], dtype=float), "b": d["b"], "c": pd.Series(d["c"], dtype=float), "cat": d["cat"], "bin": d["bin"]})
def f(x): return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else float(x)
