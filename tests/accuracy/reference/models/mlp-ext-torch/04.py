
out = []
for c in d["cases"]:
    p, z = net(c["params"], c["widths"], c["acts"], d["X"])
    y = torch.tensor(c["y"], dtype=torch.float64)
    if c["task"] == 0:
        loss = F.poisson_nll_loss(z[:, 0], y, log_input=True, full=False)
    elif c["task"] == 2:
        yi = y.long()
        if c.get("focal") is not None:
            lp = F.log_softmax(z, 1).gather(1, yi[:, None])[:, 0]
            loss = (-(1 - lp.exp()) ** c["focal"] * lp).mean()
        else:
            loss = F.cross_entropy(z, yi, weight=torch.tensor(c["cw"]), label_smoothing=c["smooth"])
    else:
        s = c.get("smooth") or 0.0
        t = y * (1 - s) + 0.5 * s
        ce = F.binary_cross_entropy_with_logits(z[:, 0], t, reduction="none")
        if c.get("focal") is not None:
            pr = torch.sigmoid(z[:, 0]); pt = pr * t + (1 - pr) * (1 - t); ce = ce * (1 - pt) ** c["focal"]
        w = torch.tensor(c["cw"])[y.long()] if c.get("cw") else torch.ones_like(y)
        loss = (w * ce).sum() / w.sum()
    loss.backward()
    out.append({"loss": loss.item(), "grad": p.grad.tolist()})
print(json.dumps(out))
