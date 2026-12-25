"""MLP components against PyTorch (float64; Proving scientific accuracy §3.4).
activation case {"kind", "x": [...], "slope", "alpha"} → [value, derivative] per x (torch.nn.functional + autograd).
loss case {"widths", "acts", "task", "params", "X", "y", "loss", "delta", "q", "cw", "smooth", "focal"} → [loss, ∂loss/∂params…].
schedule case {"kind", ...} → the rate at each epoch / step (torch.optim.lr_scheduler).
train / penalties / batch_norm / class_weight: see the functions (mlp-training.* items)."""
import json, math, sys
import torch

torch.set_default_dtype(torch.float64)
F = torch.nn.functional


def act_fn(kind, slope, alpha):
    return {
        0: lambda x: x, 1: F.relu, 2: lambda x: F.leaky_relu(x, slope), 3: torch.sigmoid, 4: torch.tanh,
        5: lambda x: F.elu(x, alpha), 6: F.gelu, 7: F.selu, 8: F.silu, 9: F.mish, 10: F.softplus,
        11: F.hardswish, 12: F.hardtanh, 13: F.softsign,
    }[kind]


def fl(v):
    v = float(v)
    return None if math.isnan(v) else ("inf" if v == math.inf else "-inf" if v == -math.inf else v)


def activation(c):
    f = act_fn(c["kind"], c.get("slope", 0.01), c.get("alpha", 1.0))
    out = []
    for x in c["x"]:
        t = torch.tensor(float(x), requires_grad=True)
        y = f(t)
        y.backward()
        out += [fl(y.item()), fl(t.grad.item())]
    return out


def net(params, widths, acts, X, slope, alpha):
    off = 0
    h = torch.tensor(X, dtype=torch.float64)
    p = torch.tensor(params, dtype=torch.float64, requires_grad=True)
    for L in range(len(widths) - 1):
        fi, fo = widths[L], widths[L + 1]
        W = p[off:off + fi * fo].reshape(fo, fi)
        off += fi * fo
        b = p[off:off + fo]
        off += fo
        h = h @ W.T + b
        if L < len(widths) - 2:
            h = act_fn(acts[L], slope, alpha)(h)
    return p, h


def loss_case(c):
    p, z = net(c["params"], c["widths"], c["acts"], c["X"], 0.01, 1.0)
    y = torch.tensor(c["y"], dtype=torch.float64)
    task = c["task"]
    if task == 0:
        r = z[:, 0] - y
        k = c["loss"]
        if k == 0:
            loss = F.mse_loss(z[:, 0], y)
        elif k == 1:
            loss = F.l1_loss(z[:, 0], y)
        elif k == 2:
            loss = F.huber_loss(z[:, 0], y, delta=c["delta"])
        elif k == 3:
            loss = F.poisson_nll_loss(z[:, 0], y, log_input=True, full=False)
        elif k == 4:
            q = c["q"]
            e = y - z[:, 0]
            loss = torch.maximum(q * e, (q - 1) * e).mean()
        else:
            loss = torch.log(torch.cosh(r)).mean()
    elif task == 2:
        yi = y.long()
        w = torch.tensor(c["cw"]) if c.get("cw") else None
        if c.get("focal") is not None:
            lp = F.log_softmax(z, 1).gather(1, yi[:, None])[:, 0]
            per = -(1 - lp.exp()) ** c["focal"] * lp
            ww = w[yi] if w is not None else torch.ones_like(per)
            loss = (ww * per).sum() / ww.sum()
        else:
            loss = F.cross_entropy(z, yi, weight=w, label_smoothing=c.get("smooth") or 0.0)
    else:
        s = c.get("smooth") or 0.0
        t = y * (1 - s) + 0.5 * s
        ce = F.binary_cross_entropy_with_logits(z[:, 0], t, reduction="none")
        if c.get("focal") is not None:
            pr = torch.sigmoid(z[:, 0])
            pt = pr * t + (1 - pr) * (1 - t)
            ce = ce * (1 - pt) ** c["focal"]
        w = torch.tensor(c["cw"])[y.long()] if c.get("cw") else torch.ones_like(y)
        loss = (w * ce).sum() / w.sum()
    loss.backward()
    return [fl(loss.item())] + [fl(v) for v in p.grad.tolist()]


def schedule(c):
    S = torch.optim.lr_scheduler
    th = torch.zeros(1, requires_grad=True)
    opt = torch.optim.SGD([th], lr=c["lr"], momentum=0.9 if c["kind"] == "one_cycle" else 0.0)
    k = c["kind"]
    n = c["n"]
    if k == "plateau":
        sch = S.ReduceLROnPlateau(opt, mode="min", factor=c["factor"], patience=c["patience"])
        out = []
        for m in c["monitors"]:
            sch.step(m)
            out.append(opt.param_groups[0]["lr"])
        return out
    if k == "one_cycle":
        sch = S.OneCycleLR(opt, max_lr=c["lr"], total_steps=n, pct_start=c["pct"], div_factor=c["div"], final_div_factor=c["fdiv"], base_momentum=c["bm"], max_momentum=c["mm"], cycle_momentum=True)
        out = []
        for _ in range(n):
            g = opt.param_groups[0]
            out += [g["lr"], g["momentum"]]
            opt.step()
            sch.step()
        return out
    make = {
        "step": lambda: S.StepLR(opt, step_size=c["step"], gamma=c["gamma"]),
        "exponential": lambda: S.ExponentialLR(opt, gamma=c["gamma"]),
        "cosine": lambda: S.CosineAnnealingLR(opt, T_max=c["step"], eta_min=c["gamma"]),
        "cosine_restarts": lambda: S.CosineAnnealingWarmRestarts(opt, T_0=c["step"], T_mult=c["tmult"], eta_min=c["gamma"]),
        "linear": lambda: S.LinearLR(opt, start_factor=1.0, end_factor=c["gamma"], total_iters=c["step"]),
    }[k]
    sch = make()
    out = []
    for e in range(n):
        out.append(opt.param_groups[0]["lr"])
        opt.step()
        sch.step()
    if k == "cosine":
        # SpinoML holds eta_min after T_max (documented); torch's cosine keeps oscillating.
        out = [out[min(e, c["step"])] for e in range(n)]
    return out


def optimizer(c):
    th = torch.tensor(c["theta"], dtype=torch.float64)
    h = c["h"]
    name = c["name"]
    if name == "lbfgs":
        p = torch.tensor(c["theta"], dtype=torch.float64, requires_grad=True)
        X = torch.tensor(c["X"], dtype=torch.float64)
        y = torch.tensor(c["y"], dtype=torch.float64)
        opt = torch.optim.LBFGS([p], lr=h["lr"], max_iter=h["max_iter"], history_size=h["history"], tolerance_grad=h["tol_grad"], tolerance_change=h["tol_change"])

        def closure():
            opt.zero_grad()
            off = 0
            z = X
            for L in range(len(c["widths"]) - 1):
                fi, fo = c["widths"][L], c["widths"][L + 1]
                W = p[off:off + fi * fo].reshape(fo, fi)
                off += fi * fo
                b = p[off:off + fo]
                off += fo
                z = z @ W.T + b
                if L < len(c["widths"]) - 2:
                    z = act_fn(c["act"], 0.01, 1.0)(z)
            loss = ((z[:, 0] - y) ** 2).mean()
            loss.backward()
            return loss

        opt.step(closure)
        return [fl(v) for v in p.detach().tolist()]
    th.requires_grad_(True)
    O = torch.optim
    make = {
        "sgd": lambda: O.SGD([th], lr=h["lr"], momentum=h["momentum"], dampening=h["dampening"], nesterov=bool(h["nesterov"]), weight_decay=h["wd"]),
        "adam": lambda: O.Adam([th], lr=h["lr"], betas=(h["b1"], h["b2"]), eps=h["eps"], weight_decay=h["wd"], amsgrad=bool(h["amsgrad"])),
        "adamw": lambda: O.AdamW([th], lr=h["lr"], betas=(h["b1"], h["b2"]), eps=h["eps"], weight_decay=h["wd"], amsgrad=bool(h["amsgrad"])),
        "rmsprop": lambda: O.RMSprop([th], lr=h["lr"], alpha=h["b2"], eps=h["eps"], weight_decay=h["wd"], momentum=h["momentum"], centered=bool(h["centered"])),
        "adagrad": lambda: O.Adagrad([th], lr=h["lr"], lr_decay=h["lr_decay"], weight_decay=h["wd"], eps=h["eps"]),
        "adadelta": lambda: O.Adadelta([th], lr=h["lr"], rho=h["b2"], eps=h["eps"], weight_decay=h["wd"]),
        "nadam": lambda: O.NAdam([th], lr=h["lr"], betas=(h["b1"], h["b2"]), eps=h["eps"], weight_decay=h["wd"], momentum_decay=h["md"]),
        "radam": lambda: O.RAdam([th], lr=h["lr"], betas=(h["b1"], h["b2"]), eps=h["eps"], weight_decay=h["wd"]),
        "adamax": lambda: O.Adamax([th], lr=h["lr"], betas=(h["b1"], h["b2"]), eps=h["eps"], weight_decay=h["wd"]),
    }[name]
    opt = make()
    for g in c["grads"]:
        th.grad = torch.tensor(g, dtype=torch.float64)
        opt.step()
    return [fl(v) for v in th.detach().tolist()]


def forward(params, widths, act, X, masks=None, alpha_drop=None):
    """Linear → activation → (inverted / alpha) dropout per hidden layer, from a flat parameter tensor."""
    off = 0
    h = X
    for L in range(len(widths) - 1):
        fi, fo = widths[L], widths[L + 1]
        W = params[off:off + fi * fo].reshape(fo, fi)
        off += fi * fo
        b = params[off:off + fo]
        off += fo
        h = h @ W.T + b
        if L < len(widths) - 2:
            h = act_fn(act, 0.01, 1.0)(h)
            if masks is not None:
                keep = masks[L]
                if alpha_drop is not None:
                    A, bb, a1 = alpha_drop
                    h = torch.where(keep, A * h + bb, torch.full_like(h, -a1 * A + bb))
                else:
                    h = h * keep / (1 - masks["p"])
    return h


def batch_loss(z, y, c):
    task = c["task"]
    if task == 0:
        return F.mse_loss(z[:, 0], y)
    w = torch.tensor(c["cw"], dtype=torch.float64) if c.get("cw") else None
    if task == 2:
        return F.cross_entropy(z, y.long(), weight=w)
    ww = w[y.long()] if w is not None else torch.ones_like(y)
    return (ww * F.binary_cross_entropy_with_logits(z[:, 0], y, reduction="none")).sum() / ww.sum()


def train(c):
    """Mini-batch training in PyTorch from SpinoML's initial weights: the same batches (no shuffling), the
    same dropout masks (SpinoML's dropout-stream draws, kept when u ≥ p, unit by unit, sample by sample),
    torch.optim, weight-only L1 / L2 penalties added to each batch loss, and early stopping on the given
    validation rows (best weights restored)."""
    widths = c["widths"]
    p = torch.tensor(c["init"], dtype=torch.float64, requires_grad=True)
    X = torch.tensor(c["X"], dtype=torch.float64)
    y = torch.tensor(c["y"], dtype=torch.float64)
    h = c["opt"]
    opt = torch.optim.Adam([p], lr=h["lr"]) if h["name"] == "adam" else torch.optim.SGD([p], lr=h["lr"], momentum=h.get("momentum", 0.0))
    u = iter(c.get("draws") or [])
    pd = c.get("dropout", 0.0)
    hidden = widths[1:-1]
    alpha_drop = None
    if c.get("alpha"):
        a1 = 1.6732632423543772848170429916717 * 1.0507009873554804934193349852946
        A = 1.0 / math.sqrt((a1 * a1 * pd + 1.0) * (1.0 - pd))
        alpha_drop = (A, a1 * A * pd, a1)
    n = len(c["y"])
    B = c["batch"]
    best, best_val, stale, stopped = None, math.inf, 0, None
    history = []
    for ep in range(c["epochs"]):
        epoch_losses = []
        for s in range(0, n, B):
            idx = list(range(s, min(n, s + B)))
            masks = None
            if pd > 0:
                masks = {"p": pd}
                m = [[[] for _ in idx] for _ in hidden]
                for r in range(len(idx)):
                    for L, w in enumerate(hidden):
                        m[L][r] = [next(u) >= pd for _ in range(w)]
                for L in range(len(hidden)):
                    masks[L] = torch.tensor(m[L])
            opt.zero_grad()
            z = forward(p, widths, c["act"], X[idx], masks, alpha_drop)
            loss = batch_loss(z, y[idx], c)
            off = 0
            pen = 0.0
            for L in range(len(widths) - 1):
                Wl = p[off:off + widths[L] * widths[L + 1]]
                pen = pen + c.get("l1", 0.0) * Wl.abs().sum() + c.get("l2", 0.0) * (Wl * Wl).sum()
                off += widths[L] * widths[L + 1] + widths[L + 1]
            (loss + pen).backward()
            epoch_losses.append(loss.item())
            opt.step()
        history.append(sum(epoch_losses) / len(epoch_losses))
        if c.get("Xval"):
            with torch.no_grad():
                v = batch_loss(forward(p, widths, c["act"], torch.tensor(c["Xval"], dtype=torch.float64)), torch.tensor(c["yval"], dtype=torch.float64), {**c, "cw": None}).item()
            if v + c["minImprovement"] < best_val:
                best_val, stale, best = v, 0, p.detach().clone()
            else:
                stale += 1
                if stale >= c["patience"]:
                    stopped = ep + 1
                    break
    if c.get("returnHistory"):
        return history
    out = (best if best is not None else p.detach()).tolist()
    return [fl(v) for v in out] + ([stopped if stopped is not None else -1] if c.get("Xval") else [])


def penalties(c):
    pr = torch.tensor(c["params"], dtype=torch.float64, requires_grad=True)
    off, pen = 0, 0.0
    w = c["widths"]
    for L in range(len(w) - 1):
        Wl = pr[off:off + w[L] * w[L + 1]]
        pen = pen + c["l1"] * Wl.abs().sum() + c["l2"] * (Wl * Wl).sum()
        off += w[L] * w[L + 1] + w[L + 1]
    pen.backward()
    return [fl(pen.item())] + [fl(v) for v in pr.grad.tolist()]


def batch_norm(c):
    N, C = c["N"], c["C"]
    x = torch.tensor(c["x"], dtype=torch.float64).reshape(N, C).requires_grad_(True)
    bn = torch.nn.BatchNorm1d(C, eps=c["eps"], momentum=c["momentum"]).double()
    with torch.no_grad():
        bn.weight.copy_(torch.tensor(c["gamma"]))
        bn.bias.copy_(torch.tensor(c["beta"]))
        bn.running_mean.copy_(torch.tensor(c["rm"]))
        bn.running_var.copy_(torch.tensor(c["rv"]))
    bn.train()
    out = bn(x)
    out.backward(torch.tensor(c["dout"], dtype=torch.float64).reshape(N, C))
    bn.eval()
    with torch.no_grad():
        ev = bn(torch.tensor(c["x"], dtype=torch.float64).reshape(N, C))
    vals = out.detach().ravel().tolist() + bn.running_mean.tolist() + bn.running_var.tolist() + ev.ravel().tolist() + x.grad.ravel().tolist() + bn.weight.grad.tolist() + bn.bias.grad.tolist()
    return [fl(v) for v in vals]


def class_weight(c):
    from sklearn.utils.class_weight import compute_class_weight
    import numpy as np
    cls = np.array(c["classes"])
    cw = c["cw"]
    if cw == "balanced":
        return compute_class_weight("balanced", classes=cls, y=np.array(c["y"])).tolist()
    return compute_class_weight({int(k): v for k, v in cw.items()}, classes=cls, y=np.array(c["y"])).tolist()


if __name__ == "__main__":
    d = json.load(sys.stdin)
    item = d["item"]
    fn = {"activation": activation, "loss": loss_case, "schedule": schedule, "optimizer": optimizer, "train": train, "penalties": penalties, "batch_norm": batch_norm, "class_weight": class_weight}
    print(json.dumps({"results": [fn[c["what"]](c) for c in d["cases"]]}))
