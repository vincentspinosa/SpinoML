import json, sys, numpy as np
from sklearn import metrics as M
from statsmodels.stats.proportion import proportion_confint
d = json.loads(sys.stdin.read()); y = np.array(d["y"]); p = np.array(d["p"]); s = np.array(d["s"])
o = dict(accuracy=M.accuracy_score(y, p), balanced_accuracy=M.balanced_accuracy_score(y, p), precision=M.precision_score(y, p), recall=M.recall_score(y, p), f1=M.f1_score(y, p),
  specificity=M.recall_score(y, p, pos_label=0), mcc=M.matthews_corrcoef(y, p), cohen_kappa=M.cohen_kappa_score(y, p), jaccard=M.jaccard_score(y, p), log_loss=M.log_loss(y, s), brier=M.brier_score_loss(y, s),
  roc_auc=M.roc_auc_score(y, s), average_precision=M.average_precision_score(y, s))
o["wilson"] = list(proportion_confint(int((y == p).sum()), len(y), method="wilson"))
fpr, tpr, th = M.roc_curve(y, s, drop_intermediate=False); j = tpr - fpr; o["youden"] = float(th[np.argmax(j)])
pre, rec, th2 = M.precision_recall_curve(y, s); f = 2 * pre[:-1] * rec[:-1] / np.maximum(pre[:-1] + rec[:-1], 1e-300); o["f1t"] = float(th2[np.argmax(f)])
pr_, rc_, f_, su_ = M.precision_recall_fscore_support(y, p); o["report"] = [pr_.tolist(), rc_.tolist(), f_.tolist(), su_.tolist()]
print(json.dumps(o))
