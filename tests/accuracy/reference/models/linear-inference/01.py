
import json, sys, warnings, numpy as np
warnings.filterwarnings("ignore")
d = json.loads(sys.stdin.read())
X = np.array(d["X"]); y = np.array(d["y"]); w = np.array(d["w"])
def out(o): print(json.dumps(o, default=lambda v: v.tolist() if hasattr(v, "tolist") else float(v)))
