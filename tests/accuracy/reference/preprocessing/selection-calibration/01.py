
import json, sys, warnings, numpy as np
warnings.filterwarnings("ignore")
from sklearn.linear_model import LinearRegression, LogisticRegression, Lasso
from sklearn.naive_bayes import GaussianNB
d = json.loads(sys.stdin.read())
X = np.array(d["X"]); yr = np.array(d["yr"]); yb = np.array(d["yb"]); ym = np.array(d["ym"])
def out(o): print(json.dumps(o, default=lambda v: v.tolist() if hasattr(v, "tolist") else (bool(v) if isinstance(v, np.bool_) else float(v))))
