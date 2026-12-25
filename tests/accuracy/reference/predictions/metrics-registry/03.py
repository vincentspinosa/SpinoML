import json, sys, numpy as np
from sklearn import metrics as M
from scipy import stats
d = json.loads(sys.stdin.read()); y = np.array(d["y"]); p = np.array(d["p"]); lo = np.array(d["lo"]); hi = np.array(d["hi"])
r2 = M.r2_score(y, p); n = len(y)
o = dict(mae=M.mean_absolute_error(y, p), mse=M.mean_squared_error(y, p), rmse=M.root_mean_squared_error(y, p), r2=r2, adjusted_r2=1 - (1 - r2) * (n - 1) / (n - 3 - 1), explained_variance=M.explained_variance_score(y, p),
  median_absolute_error=M.median_absolute_error(y, p), max_error=M.max_error(y, p), mape=100 * M.mean_absolute_percentage_error(y, p), msle=M.mean_squared_log_error(y, p), rmsle=M.root_mean_squared_log_error(y, p),
  poisson_deviance=M.mean_poisson_deviance(y, p), gamma_deviance=M.mean_gamma_deviance(y, p), tweedie_deviance=M.mean_tweedie_deviance(y, p, power=1.5), pinball_loss=M.mean_pinball_loss(y, p, alpha=0.9),
  d2_absolute_error=M.d2_absolute_error_score(y, p), d2_pinball=M.d2_pinball_score(y, p, alpha=0.25), d2_tweedie=M.d2_tweedie_score(y, p, power=2),
  wape=np.abs(y - p).sum() / np.abs(y).sum(), pearson_r=stats.pearsonr(y, p)[0], spearman_rho=stats.spearmanr(y, p)[0], interval_coverage=np.mean((y >= lo) & (y <= hi)), interval_width=np.mean(hi - lo))
print(json.dumps(o))
