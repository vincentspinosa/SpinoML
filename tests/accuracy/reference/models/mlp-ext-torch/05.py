
def run(make, n, beta=False):
    th = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([th], lr=0.1)
    sch = make(opt); out = []
    for _ in range(n):
        g = opt.param_groups[0]
        out.append([g["lr"], g["betas"][0]] if beta else g["lr"])
        opt.step(); sch.step()
    return out
S = torch.optim.lr_scheduler
print(json.dumps({
  "wr": run(lambda o: S.CosineAnnealingWarmRestarts(o, T_0=3, T_mult=2, eta_min=0.001), 46),
  "lin": run(lambda o: S.LinearLR(o, start_factor=1.0, end_factor=0.2, total_iters=8), 12),
  "oc": run(lambda o: S.OneCycleLR(o, max_lr=0.05, total_steps=37, pct_start=0.25, div_factor=20, final_div_factor=1e3, base_momentum=0.8, max_momentum=0.95), 37, True)}))
