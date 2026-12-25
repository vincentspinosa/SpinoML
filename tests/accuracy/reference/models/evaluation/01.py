
import json, sys, warnings, numpy as np
warnings.filterwarnings("ignore")
d = json.loads(sys.stdin.read())
X = np.array(d["X"], dtype=float); y = np.array(d["y"])
tr = np.array(d["train"], dtype=int); te = np.array(d["test"], dtype=int)
def out(o): print(json.dumps(o, default=lambda v: v.tolist() if hasattr(v, "tolist") else float(v)))
