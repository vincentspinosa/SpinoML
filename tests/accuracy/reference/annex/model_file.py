"""Model files (Proving scientific accuracy §3.8).
save_load / checkpoint — SpinoML against itself: the predictions (or parameters) after the file round trip
  must equal, bit for bit, those of the model in memory (or of the uninterrupted fit), sent as "expected".
independent_read — from the exported .spinoml text alone (JSON), predictions recomputed here without SpinoML:
  linear models as X · coef + intercept in NumPy (softmax / sigmoid for the logistic), trees and forests by
  walking the exported nodes (32-byte records: feature, left, right, n as int32, then threshold and value as
  float64 — a leaf's first word, feature −1 and left −1, is a NaN pattern that JSON writes as null; left when
  x ≤ threshold), the MLP by loading its weights into torch.nn.Linear layers, k-means as the
  nearest centre, PCA as (X − mean) · componentsᵀ."""
import json, math, struct, sys
import numpy as np


def nodes_of(flat):
    out = []
    for i in range(0, len(flat), 4):
        # A leaf's first word (feature −1, left −1) is a NaN bit pattern, written as null in JSON.
        if flat[i] is None:
            out.append((-1, -1, -1, 0.0, flat[i + 3]))
            continue
        b = struct.pack("<4d", *flat[i:i + 4])
        f, l, r, n = struct.unpack("<4i", b[:16])
        thr, val = struct.unpack("<2d", b[16:])
        out.append((f, l, r, thr, val))
    return out


def walk(nodes, root, x):
    i = root
    while nodes[i][1] >= 0:
        f, l, r, thr, _ = nodes[i]
        i = l if x[f] <= thr else r
    return i


def independent(c):
    f = json.loads(c["file"])
    st = f["algorithmState"]["state"]
    X = np.array(c["X"], float)
    k = st["kind"]
    if k in ("linear", "ridge", "lasso", "elastic_net"):
        return (X @ np.array(st["coef"]) + st["intercept"]).tolist()
    if k == "logistic":
        p = X.shape[1]
        if st["binary"]:
            z = X @ np.array(st["coef"][:p]) + st["intercept"][0]
            p1 = 1 / (1 + np.exp(-z))
            return np.column_stack([1 - p1, p1]).ravel().tolist()
        W = np.array(st["coef"]).reshape(st["nClasses"], p)
        z = X @ W.T + np.array(st["intercept"])
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return (e / e.sum(axis=1, keepdims=True)).ravel().tolist()
    if k in ("tree_reg", "tree_clf", "rf_reg", "rf_clf"):
        nodes = nodes_of(st["nodes"])
        roots = st.get("treeRoots", [st.get("root", 0)])
        K = st["nClasses"]
        probs = np.array(st["classProbs"], float)
        out = []
        for x in X:
            leaves = [walk(nodes, r, x) for r in roots]
            if K:
                out += np.mean([probs[l * K:(l + 1) * K] for l in leaves], axis=0).tolist()
            else:
                out.append(float(np.mean([nodes[l][4] for l in leaves])))
        return out
    if k == "mlp":
        import torch
        torch.set_default_dtype(torch.float64)
        F = torch.nn.functional
        acts = {"relu": F.relu, "tanh": torch.tanh, "sigmoid": torch.sigmoid, "identity": lambda v: v, "gelu": F.gelu, "elu": F.elu, "selu": F.selu, "silu": F.silu}
        w = st["widths"]
        layers, off = [], 0
        for L in range(len(w) - 1):
            lin = torch.nn.Linear(w[L], w[L + 1])
            with torch.no_grad():
                lin.weight.copy_(torch.tensor(st["params"][off:off + w[L] * w[L + 1]]).reshape(w[L + 1], w[L]))
                off += w[L] * w[L + 1]
                lin.bias.copy_(torch.tensor(st["params"][off:off + w[L + 1]]))
                off += w[L + 1]
            layers.append(lin)
        h = torch.tensor(X)
        with torch.no_grad():
            for L, lin in enumerate(layers):
                h = lin(h)
                if L < len(layers) - 1:
                    h = acts[st["hiddenActivation"]](h)
        if st["task"] == "regression":
            return h.ravel().tolist()
        if st["task"] == "binary":
            p1 = torch.sigmoid(h.ravel())
            return torch.stack([1 - p1, p1], dim=1).ravel().tolist()
        return torch.softmax(h, dim=1).ravel().tolist()
    if k == "kmeans":
        C = np.array(st["centers"]).reshape(st["nClusters"], -1)
        return np.argmin(((X[:, None, :] - C[None]) ** 2).sum(-1), axis=1).astype(float).tolist()
    if k == "pca":
        V = np.array(st["components"]).reshape(st["nComponents"], -1)
        return ((X - np.array(st["mean"])) @ V.T).ravel().tolist()
    raise ValueError(k)


d = json.load(sys.stdin)
print(json.dumps({"results": [independent(c) if d["item"] == "independent_read" else c["expected"] for c in d["cases"]]}))
