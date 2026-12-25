#!/usr/bin/env python3
"""
Reference for SpinoML's anomaly metrics: sklearn.metrics.roc_auc_score and average_precision_score
on the outlier label (1 = outlier) and the anomaly score (higher = more abnormal), and the share of
rows predicted −1 (NumPy). stdin: {"cases": [{"yTrue": [...], "yPred": [...], "scores": [...]}]}.
A metric scikit-learn refuses (ValueError), or computes while warning that it is undefined
(UndefinedMetricWarning, "No positive class found…": the value is meaningless), is null — SpinoML
must report it as undefined then (Proving scientific accuracy §3.6.1).
"""
import json
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score

from common import emit


from sklearn.exceptions import UndefinedMetricWarning


def safe(f):
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            v = float(f())
        if any(issubclass(w.category, UndefinedMetricWarning) or "No positive class" in str(w.message) for w in caught):
            return None
        return v
    except ValueError:
        return None


def main():
    out = []
    for c in json.load(sys.stdin)["cases"]:
        yt = np.array(c["yTrue"])
        s = np.array(c["scores"], dtype=float)
        yp = np.array(c["yPred"])
        out.append({
            "anomaly_roc_auc": safe(lambda: roc_auc_score(yt, s)),
            "anomaly_average_precision": safe(lambda: average_precision_score(yt, s)),
            "outlier_share": float(np.mean(yp == -1)),
        })
    emit({"results": out, "versions": {"numpy": np.__version__, "scikit-learn": sklearn.__version__}})


if __name__ == "__main__":
    main()
