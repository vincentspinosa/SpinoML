import json, sys, numpy as np
from scipy import stats
from statsmodels.stats.contingency_tables import mcnemar
from sklearn.metrics import roc_auc_score
d = json.loads(sys.stdin.read()); d1 = np.array(d["d1"]); d2 = np.array(d["d2"]); y = np.array(d["y"]); s1 = np.array(d["s1"]); s2 = np.array(d["s2"])
o = {}
m = mcnemar([[10, 7], [2, 30]], exact=True); o["mx"] = [m.statistic, m.pvalue]
m = mcnemar([[10, 27], [12, 30]], exact=False, correction=True); o["mc"] = [m.statistic, m.pvalue]
t = stats.ttest_1samp(d1, 0); o["t"] = [t.statistic, t.pvalue]
w = stats.wilcoxon(d1); o["w1"] = [w.statistic, w.pvalue]
w = stats.wilcoxon(d2); o["w2"] = [w.statistic, w.pvalue]
pos, neg = s1[y == 1], s1[y == 0]
def comps(s):
    P, Q = s[y == 1], s[y == 0]
    psi = lambda a, b: (a > b) + 0.5 * (a == b)
    v10 = np.array([psi(p, Q).mean() for p in P]); v01 = np.array([psi(P, q).mean() for q in Q])
    return v10, v01
a10, a01 = comps(s1); b10, b01 = comps(s2)
S10 = np.cov(np.vstack([a10, b10])); S01 = np.cov(np.vstack([a01, b01]))
var = (S10[0, 0] + S10[1, 1] - 2 * S10[0, 1]) / len(a10) + (S01[0, 0] + S01[1, 1] - 2 * S01[0, 1]) / len(a01)
z = (roc_auc_score(y, s1) - roc_auc_score(y, s2)) / np.sqrt(var)
o["dl"] = [roc_auc_score(y, s1), roc_auc_score(y, s2), z, 2 * stats.norm.sf(abs(z))]
o["ct"] = [np.mean(d1) / np.sqrt((1 / 12 + 0.25) * np.var(d1, ddof=1))]
print(json.dumps(o))
