
import json, sys, warnings, numpy as np
warnings.filterwarnings("ignore")
d = json.loads(sys.stdin.read())
X = np.array(d["X"]); yr = np.array(d["yr"]); yb = np.array(d["yb"]); ym = np.array(d["ym"]); w = np.array(d["w"])
