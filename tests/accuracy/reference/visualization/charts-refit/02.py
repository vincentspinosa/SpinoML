import json, sys, numpy as np
d = json.loads(sys.stdin.read()); print(json.dumps({"mse": float(np.mean((np.array(d["y"]) - np.array(d["p"])) ** 2))}))
