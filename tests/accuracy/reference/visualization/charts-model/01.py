import json, sys, numpy as np
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score, silhouette_samples
from sklearn.calibration import calibration_curve
d = json.loads(sys.stdin.read()); y = np.array(d["y"]); s = np.array(d["s"]); p = np.array(d["p"]); X = np.array(d["X"]); lab = np.array(d["lab"])
o = {}
f, t, th = roc_curve(y, s); o["fpr"] = f.tolist(); o["tpr"] = t.tolist(); o["rth"] = [None if not np.isfinite(v) else v for v in th]; o["auc"] = [auc(f, t)]
pr, rc, th2 = precision_recall_curve(y, s); o["p"] = pr.tolist(); o["r"] = rc.tolist(); o["pth"] = th2.tolist(); o["ap"] = [average_precision_score(y, s)]
for st in ["uniform", "quantile"]:
    pt, pp = calibration_curve(y, p, n_bins=7, strategy=st); o["ct_" + st] = pt.tolist(); o["cp_" + st] = pp.tolist()
m = lab >= 0; sv = np.full(len(lab), np.nan); sv[m] = silhouette_samples(X[m], lab[m]); o["sil"] = [None if np.isnan(v) else v for v in sv]
print(json.dumps(o))
