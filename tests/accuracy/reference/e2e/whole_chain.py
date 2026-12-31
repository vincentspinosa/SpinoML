"""The whole chain of the package against scikit-learn, from the raw file to the probabilities: the ID column
deleted, the numeric columns min-max scaled (fitted on the training part), and a logistic regression with the
package's defaults.

stdin: {"raw": path of the tutorial CSV, "validation": [row index, ...], "heldOut": [row index, ...] (the rows that
       `train` held out from the training part with its default protocol: the model learns from the others),
       "proba": [P(M) of each validation row]}
stdout: {"right": max |Δ| against the right chain, "allRows": max |Δ| if the scaler had learned on every row,
         "noScaling": max |Δ| without scaling, "classesEqual": bool}
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler

c = json.load(sys.stdin)
df = pd.read_csv(c["raw"])
# The file's header ends with a comma: pandas reads an empty last column ("Unnamed: 32"), which SpinoML's
# import drops (a column without any value). Drop it here too.
df = df.dropna(axis=1, how="all")
y = (df["diagnosis"] == "M").astype(int).to_numpy()
X = df.drop(columns=["id", "diagnosis"]).to_numpy(dtype=float)
val = np.array(c["validation"], dtype=int)
train = np.array(sorted(set(range(len(df))) - set(val.tolist())), dtype=int)
# The scaler learns from the whole training part (the script); the model from the training part
# without the rows `train` holds out to evaluate it.
fit_rows = np.array(sorted(set(train.tolist()) - set(c.get("heldOut", []))), dtype=int)
got = np.array(c["proba"], dtype=float)


def chain(scaler_rows):
    Xs = X if scaler_rows is None else MinMaxScaler().fit(X[scaler_rows]).transform(X)
    m = LogisticRegression(C=1.0, max_iter=100000, tol=1e-12).fit(Xs[fit_rows], y[fit_rows])
    return m.predict_proba(Xs[val])[:, 1]


right = chain(train)
out = {
    "right": float(np.max(np.abs(right - got))),
    "allRows": float(np.max(np.abs(chain(np.arange(len(df))) - got))),
    "noScaling": float(np.max(np.abs(chain(None) - got))),
    "classesEqual": bool(np.array_equal(right >= 0.5, got >= 0.5)),
}
print(json.dumps(out))
