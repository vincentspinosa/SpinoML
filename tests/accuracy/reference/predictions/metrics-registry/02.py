import json, sys, numpy as np
from sklearn import metrics as M
from sklearn.preprocessing import label_binarize
d = json.loads(sys.stdin.read()); y = np.array(d["y"]); p = np.array(d["p"]); P = np.array(d["P"]).reshape(-1, 4)
o = dict(accuracy=M.accuracy_score(y, p), balanced_accuracy=M.balanced_accuracy_score(y, p), mcc=M.matthews_corrcoef(y, p), cohen_kappa=M.cohen_kappa_score(y, p), kappa_quadratic=M.cohen_kappa_score(y, p, weights="quadratic"),
  log_loss=M.log_loss(y, P), top_k_accuracy=M.top_k_accuracy_score(y, P, k=2), roc_auc_ovr=M.roc_auc_score(y, P, multi_class="ovr"), roc_auc_ovr_weighted=M.roc_auc_score(y, P, multi_class="ovr", average="weighted"),
  roc_auc_ovo=M.roc_auc_score(y, P, multi_class="ovo"), roc_auc_ovo_weighted=M.roc_auc_score(y, P, multi_class="ovo", average="weighted"))
Y = label_binarize(y, classes=[0, 1, 2, 3])
for a in ("macro", "weighted", "micro"):
    o["average_precision_" + a] = M.average_precision_score(Y, P, average=a)
    for f, fn in (("precision", M.precision_score), ("recall", M.recall_score), ("f1", M.f1_score)): o[f + "_" + a] = fn(y, p, average=a)
conf = P.max(axis=1); corr = (P.argmax(axis=1) == y).astype(float); b = np.minimum((conf * 10).astype(int), 9)
o["ece"] = sum(abs(corr[b == k].sum() - conf[b == k].sum()) / len(y) for k in range(10))
o["mce"] = max(abs(corr[b == k].mean() - conf[b == k].mean()) for k in range(10) if (b == k).any())
print(json.dumps(o))
