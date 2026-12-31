
import json, sys
import numpy as np
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools import add_constant
d = json.loads(sys.stdin.read())
X = np.asarray(d["X"]).reshape(-1, 3); e = np.asarray(d["e"])
Xc = add_constant(X)
lm, lmp, f, fp = het_breuschpagan(e, Xc, robust=True)
print(json.dumps({"dw": float(durbin_watson(e)), "bp": [float(lm), float(lmp)],
  "vif": [float(variance_inflation_factor(Xc, j)) for j in range(1, 4)]}))
