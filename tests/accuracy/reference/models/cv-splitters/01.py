import json, sys, numpy as np
from sklearn.model_selection import LeavePGroupsOut
d = json.loads(sys.stdin.read())
X = np.zeros((len(d['g']), 1))
print(json.dumps([[tr.tolist(), te.tolist()] for tr, te in LeavePGroupsOut(d['p']).split(X, groups=np.array(d['g']))]))
