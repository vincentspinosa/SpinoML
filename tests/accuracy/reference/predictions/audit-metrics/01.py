
import json, sys
import numpy as np
from sklearn.metrics import log_loss, median_absolute_error, matthews_corrcoef
d = json.loads(sys.stdin.read())
print(json.dumps({
  "ll": float(log_loss(d["y"], np.c_[1 - np.array(d["p"]), d["p"]], labels=[0, 1])),
  "medae": float(median_absolute_error(d["yr"], d["pr"])),
  "mcc0": float(matthews_corrcoef([1, 1, 1], [1, 1, 1])),
}))
