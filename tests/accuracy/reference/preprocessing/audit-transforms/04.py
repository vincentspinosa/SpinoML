
import json, sys, warnings
import numpy as np
from sklearn.preprocessing import KBinsDiscretizer
warnings.filterwarnings("ignore")
x = np.asarray(json.loads(sys.stdin.read())["x"], dtype=np.float64).reshape(-1, 1)
kb = KBinsDiscretizer(n_bins=8, encode="ordinal", strategy="quantile", subsample=None).fit(x)
print(json.dumps({"edges": kb.bin_edges_[0].tolist(), "bins": kb.transform(x).ravel().tolist()}))
