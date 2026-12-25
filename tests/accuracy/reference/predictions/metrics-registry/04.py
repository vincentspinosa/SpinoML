import json, sys, numpy as np
from sklearn import metrics as M
from sklearn.metrics.cluster import contingency_matrix
d = json.loads(sys.stdin.read())
print(json.dumps({"ami": [M.adjusted_mutual_info_score(d["a"], d["b"]), M.adjusted_mutual_info_score(d["a"], d["one"]), M.adjusted_mutual_info_score(d["b"], d["a"])], "cont": contingency_matrix(d["a"], d["b"]).tolist()}))
