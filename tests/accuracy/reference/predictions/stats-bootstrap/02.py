
import json, sys
from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.multitest import multipletests
p = json.loads(sys.stdin.read())["p"]
print(json.dumps({
  "w": [list(proportion_confint(k, n, alpha=0.05, method="wilson")) for k, n in [(0, 10), (7, 10), (45, 1000), (10, 10)]]
     + [list(proportion_confint(3, 40, alpha=0.1, method="wilson"))],
  "bh": multipletests(p, method="fdr_bh")[1].tolist(),
  "bo": multipletests(p, method="bonferroni")[1].tolist(),
}))
