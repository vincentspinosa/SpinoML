import json, sys
from sklearn.metrics.cluster import contingency_matrix
d = json.loads(sys.stdin.read())
print(json.dumps({"cont": contingency_matrix(d["a"], d["b"]).tolist()}))
