#!/usr/bin/env python3
"""
Reference for SpinoML's baselines: sklearn.dummy.DummyRegressor(strategy=mean|median) and
DummyClassifier(strategy="prior"), fitted on the given rows, predicting every row.
stdin: {"cases": [{"kind": "regressor"|"classifier", "strategy": ..., "corpus": name | null,
                   "target": col | null, "y": [...] | null, "train": [rows]}]}
stdout: {"results": [{"predictions": [...], "proba": [[...]] | null}]}
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier, DummyRegressor

from common import column, emit


def main():
    out = []
    for c in json.load(sys.stdin)["cases"]:
        y = np.array(column(c["corpus"], c["target"]) if c.get("corpus") else c["y"], dtype=float)
        tr = np.array(c["train"], dtype=int)
        X = np.zeros((len(y), 1))
        if c["kind"] == "regressor":
            m = DummyRegressor(strategy=c["strategy"]).fit(X[tr], y[tr])
            out.append({"predictions": m.predict(X).tolist(), "proba": None})
        else:
            yi = y.astype(int)
            k = int(c["k"])
            m = DummyClassifier(strategy="prior").fit(X[tr], yi[tr])
            proba = np.zeros((len(y), k))
            proba[:, m.classes_] = m.predict_proba(X)
            out.append({"predictions": m.predict(X).astype(float).tolist(), "proba": proba.tolist()})
    emit({"results": out, "versions": {"numpy": np.__version__, "scikit-learn": sklearn.__version__}})


if __name__ == "__main__":
    main()
