import json, sys, numpy as np
from sklearn import metrics as M
d = json.loads(sys.stdin.read()); y = np.array(d["y"]); p = np.array(d["p"])
o = dict(mae=M.mean_absolute_error(y, p), mse=M.mean_squared_error(y, p), rmse=M.root_mean_squared_error(y, p), r2=M.r2_score(y, p),
  median_absolute_error=M.median_absolute_error(y, p), max_error=M.max_error(y, p), mape=100 * M.mean_absolute_percentage_error(y, p))
print(json.dumps(o))
