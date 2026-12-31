import json, sys, numpy as np
from sklearn import metrics as M
d = json.loads(sys.stdin.read()); y = np.array(d["y"]); p = np.array(d["p"]); P = np.array(d["P"]).reshape(-1, 4)
o = dict(accuracy=M.accuracy_score(y, p), balanced_accuracy=M.balanced_accuracy_score(y, p), mcc=M.matthews_corrcoef(y, p), log_loss=M.log_loss(y, P),
  roc_auc_ovr=M.roc_auc_score(y, P, multi_class="ovr"))
for a in ("macro", "weighted"):
    for f, fn in (("precision", M.precision_score), ("recall", M.recall_score), ("f1", M.f1_score)): o[f + "_" + a] = fn(y, p, average=a)
conf = P.max(axis=1); corr = (P.argmax(axis=1) == y).astype(float); b = np.minimum((conf * 10).astype(int), 9)
o["ece"] = sum(abs(corr[b == k].sum() - conf[b == k].sum()) / len(y) for k in range(10))
print(json.dumps(o))
