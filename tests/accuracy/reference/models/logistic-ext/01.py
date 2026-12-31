
import json, sys, warnings, numpy as np
warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression as LR
d = json.loads(sys.stdin.read())
X = np.array(d["X"]); yb = np.array(d["yb"]); ym = np.array(d["ym"]); w = np.array(d["w"])
def flat(m): return np.concatenate([m.coef_.ravel(), np.atleast_1d(m.intercept_)]).tolist()
