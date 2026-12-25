import json, sys, numpy as np
from sklearn.metrics import roc_auc_score
d = json.loads(sys.stdin.read()); print(json.dumps({"auc": roc_auc_score(d["y"], d["p"])}))
