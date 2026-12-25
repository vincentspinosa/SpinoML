
out = []
for c in d["cases"]:
    z = forward(c["params"], c["widths"], c["acts"], d["X"])
    y = np.array(c["y"], dtype=float)
    t = c["task"]
    if t == 0:
        k = c.get("loss", 0); y = y.reshape(z.shape); e = z - y
        if k == 3: l = np.exp(z) - y * z
        elif k == 4:
            q = c["quantile"]; l = np.where(e > 0, (1 - q) * e, -q * e)
        else: l = np.log(np.cosh(e))
        loss = l.mean()
    elif t == 1:
        p = np.clip(expit(z[:, 0]), 1e-7, 1 - 1e-7)
        s = c.get("smooth", 0) or 0
        tt = y * (1 - s) + 0.5 * s
        ce = -(tt * np.log(p) + (1 - tt) * np.log(1 - p))
        if c.get("focal") is not None:
            pt = p * tt + (1 - p) * (1 - tt); ce = ce * (1 - pt) ** c["focal"]
        w = np.array(c["cw"])[y.astype(int)] if c.get("cw") else np.ones_like(y)
        loss = (w * ce).sum() / w.sum()
    else:
        zz = z - z.max(axis=1, keepdims=True); P = np.exp(zz); P /= P.sum(axis=1, keepdims=True)
        P = np.clip(P, 1e-7, 1 - 1e-7); yi = y.astype(int); K = z.shape[1]
        cw = np.array(c["cw"]) if c.get("cw") else np.ones(K)
        py = P[np.arange(len(yi)), yi]
        if c.get("focal") is not None:
            l = -(1 - py) ** c["focal"] * np.log(py); loss = (cw[yi] * l).sum() / cw[yi].sum()
        else:
            s = c.get("smooth", 0) or 0
            nll = cw[yi] * -np.log(py); sm = (-np.log(P) * cw).sum(axis=1)
            loss = ((1 - s) * nll.sum() + s / K * sm.sum()) / cw[yi].sum()
    pen = 0.0
    off = 0; ws = c["widths"]
    for L in range(len(ws) - 1):
        nW = ws[L] * ws[L + 1]; W = np.array(c["params"][off:off + nW]); off += nW + ws[L + 1]
        pen += (c.get("l1") or 0) * np.abs(W).sum() + (c.get("l2") or 0) * (W ** 2).sum()
    out.append(float(loss + pen))
print(json.dumps(out))
