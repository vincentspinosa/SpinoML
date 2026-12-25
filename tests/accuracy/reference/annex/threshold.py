"""Binary probability threshold (Proving scientific accuracy §3.6): the predicted class is the positive one
exactly when its probability is ≥ t (NumPy, on SpinoML's own probabilities)."""
import json, sys
import numpy as np

d = json.load(sys.stdin)
print(json.dumps({"results": [(np.array(c["p1"]) >= c["t"]).astype(int).tolist() for c in d["cases"]]}))
